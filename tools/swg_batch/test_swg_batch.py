"""Self-contained stdlib unittest suite of swg_batch (runs under `python3 -I -B -W error`).

A fake hosted binary (`swangpu`) and a fake `swg-serve` (swg-serve/1 NDJSON) are generated per test; they implement
only the observable contract the wrapper relies on (INPUT -> PRINT / norm_end / Errfile / swg_run.jsonl / outputs /
SWG_CAPSULE; hello / load_stage21 / run_stage21 / unload_stage21 / stats / shutdown).  The real end-to-end parity
proof against serial SWAN 41.51 is the lane's live smoke, not this file.
"""

import io
import os
import shutil
import stat
import struct
import sys
import tempfile
import unittest
import zlib
from contextlib import redirect_stderr, redirect_stdout

_TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)

from swg_batch import SUMMARY_FORMAT  # noqa: E402
from swg_batch.__main__ import main  # noqa: E402
from swg_batch.manifest import (analyze_deck, discover_cases_dir, expand_template, load_manifest,  # noqa: E402
                                render_template)
from swg_batch.runner import (case_forcing, compare_trees, f32, f32_bits, leesel_real, read_capsule_scalars,  # noqa: E402
                              swan_wdic)
from swg_batch.swanrun import (BatchError, lex_swan, loads_strict, parse_run_record, read_json_strict,  # noqa: E402
                               swanrun)

PY = sys.executable

# ------------------------------------------------------------------------------------------------ fixtures
SPEC2D = """SWAN   1                                Swan standard spectral file, version
$   Data produced by SWAN version 41.51
LOCATIONS                               locations in x-y-space
     1                                  number of locations
   0.0000E+00   0.0000E+00
AFREQ                                   absolute frequencies in Hz
     2                                  number of frequencies
    0.1000
    0.2000
CDIR                                    spectral Cartesian directions in degr
     2                                  number of directions
      0.0000
    180.0000
QUANT
     1                                  number of quantities in table
VaDens                                  variance densities in m2/Hz/degr
m2/Hz/degr                              unit
   -0.9900E+02                          exception value
FACTOR
   0.1E-01
     1     2
     3     4
"""
SPEC1D = """SWAN   1                                Swan standard spectral file, version
AFREQ                                   absolute frequencies in Hz
     2                                  number of frequencies
    0.1000
    0.2000
CDIR                                    spectral Cartesian directions in degr
     0                                  number of directions
QUANT
     3                                  number of quantities
VaDens                                  variance densities
"""

TEMPLATE = """$ swg-batch test template
PROJ 'T' '01'
SET LEVEL {{LEVEL}}
CGRID 0. 0. 0. 1000. 1000. 10 10 CIRCLE 36 0.05 1. 31
INPGRID BOTTOM 0. 0. 0. 10 10 100. 100. EXC -99.
READINP BOTTOM 1. 'bot.dat' 3 0 FREE
WIND {{U10}} {{WDIR}}
BOU SIDE W CCW CON FILE '{{BND}}' 1
GEN3
BREAKING
FRICTION
$ a paired comment $ TRIAD
BLOCK 'COMPGRID' NOHEAD 'out.mat' LAYOUT 3 HS TM01 DSPR
COMPUTE
STOP
"""

FAKE_SWANGPU = r'''#!/usr/bin/env python3
# fake hosted SWAN_GPU binary for tests: behaviour from "$ FAKE key=value" comment lines of INPUT
import hashlib, json, os, struct, sys, time, zlib
sys.dont_write_bytecode = True
sys.path.insert(0, os.environ["FAKE_TOOLS"])
deck = open("INPUT").read()
opts = {}
for ln in deck.splitlines():
    if ln.startswith("$ FAKE "):
        for kv in ln[7:].split():
            k, v = kv.split("=", 1)
            opts[k] = v
if os.environ.get("FAKE_FORCE_STATUS"):
    opts["status"] = os.environ["FAKE_FORCE_STATUS"]
time.sleep(float(opts.get("sleep", "0")))
open("PRINT", "w").write("fake PRINT\n" + deck)
status = int(opts.get("status", "0"))
fallback = os.environ.get("SWG_FALLBACK", "cpu")
if status == 1 and fallback == "none":
    status = -4
rec = os.environ.get("SWG_RUN_RECORD", "swg_run.jsonl")
if opts.get("record") != "none":
    with open(rec, "w") as f:
        f.write(json.dumps({"type": "run", "record_version": 1}) + "\n")
        if opts.get("record") == "dupkey":
            f.write('{"type":"dispatch","n":1,"advance_status":0,"advance_status":0,"gpu_admitted":true}\n')
        else:
            f.write(json.dumps({"type": "dispatch", "n": 1, "backend": (os.environ.get("SWG_BACKEND") or "cuda") if status == 0 else "fortran",
                                "fallback": fallback, "advance_status": status, "gpu_admitted": status == 0,
                                "reason": "" if status == 0 else "options not gpu-validated: obstacles.numobs",
                                "solve": {"slice": "m1pos"} if status == 0 else None,
                                "error": None if status >= 0 else "refused"}) + "\n")
if os.environ.get("SWG_CAPSULE") and opts.get("capsule") != "none":
    from swg_batch.manifest import analyze_deck
    from swg_batch.runner import case_forcing, f32
    info = analyze_deck(deck, ".")
    wlev, u10, wdic, dnorth = case_forcing(info)
    if opts.get("capsule") == "badwlev":
        wlev = wlev + 1.0
    ents = [("WLEV", 2, struct.pack("<f", wlev)), ("U10", 2, struct.pack("<f", u10)), ("WDIC", 2, struct.pack("<f", wdic)),
            ("DNORTH", 2, struct.pack("<f", dnorth)), ("IWIND", 1, struct.pack("<i", 3 if info["wind_present"] else 0)),
            ("VARWI", 4, struct.pack("<i", 0)), ("BNAUT", 4, struct.pack("<i", 1 if info["bnaut"] else 0))]
    buf = bytearray(b"SWGCAPS1" + struct.pack("<II", 1, 0x01020304)); crcs = bytearray()
    for name, dt, pl in ents:
        h = struct.pack("<IIII", 0x43455253, 0, dt, 0) + struct.pack("<4q", 1, 1, 1, 1) + struct.pack("<4q", 1, 1, 1, 1)
        h += struct.pack("<QQIIIIq", 1, len(pl), 0, len(name), 0, 0, 0)
        h += name.encode() + bytes((8 - len(name) % 8) % 8)
        r = h + pl + bytes((8 - len(pl) % 8) % 8)
        c = zlib.crc32(r) & 0xFFFFFFFF
        buf += r + struct.pack("<II", c, 0); crcs += struct.pack("<I", c)
    buf += b"SWGCEND1" + struct.pack("<II", len(ents), zlib.crc32(bytes(crcs)) & 0xFFFFFFFF)
    open(os.environ["SWG_CAPSULE"] + ".0001.swgc", "wb").write(buf)
if opts.get("errfile"):
    open("Errfile", "w").write(opts["errfile"].replace("_", " ") + ": fake message\n")
if status < 0:
    open("Errfile", "a").write("Terminating error: GPU refused\n")
    sys.exit(0)
from swg_batch.swanrun import deck_output_files, lex_swan
for nm in deck_output_files(lex_swan(deck)):
    open(nm, "wb").write(hashlib.sha256(deck.encode()).digest())
if opts.get("norm_end", "1") == "1":
    open("norm_end", "w").write("normal end\n")
sys.exit(int(opts.get("rc", "0")))
'''

FAKE_SERVE = r'''#!/usr/bin/env python3
# fake swg-serve speaking swg-serve/1 NDJSON; FAKE_SERVE_MODE = ok | refuse_load | bad_crc | refuse_run | implemented
import json, os, sys, zlib
sys.dont_write_bytecode = True
sys.path.insert(0, os.environ["FAKE_TOOLS"])
from swg_batch.swanrun import loads_strict  # requests must be strict JSON (no NaN / duplicate keys)
mode = os.environ.get("FAKE_SERVE_MODE", "ok")
log = open(os.environ["FAKE_SERVE_LOG"], "a")
args = sys.argv[1:]
assert args[0] == "--backend" and args[2] == "--allow-root", args
if os.environ.get("FAKE_SERVE_ARGV_LOG"):
    with open(os.environ["FAKE_SERVE_ARGV_LOG"], "a") as af:
        af.write(json.dumps(args) + "\n")
root = args[3]
loaded = {}
for line in sys.stdin:
    r = loads_strict(line)
    log.write(line if line.endswith("\n") else line + "\n"); log.flush()
    op, rid = r["op"], r["id"]
    def reply(**kw):
        sys.stdout.write(json.dumps(dict({"id": rid, "ok": True}, **kw)) + "\n"); sys.stdout.flush()
    def refuse(msg):
        sys.stdout.write(json.dumps({"id": rid, "ok": False, "error": msg}) + "\n"); sys.stdout.flush()
    if op == "hello":
        reply(protocol="swg-serve/1", backend="cuda" if args[1] == "auto" else args[1])
    elif op == "load_stage21":
        if mode == "refuse_load":
            refuse("capsule: feature gate refused"); continue
        assert os.path.isfile(r["capsule"]) and r["capsule"].startswith(root)
        loaded[r["name"]] = r
        reply(admission="gpu-implemented" if mode == "implemented" else "gpu-validated", fast_rebind=True)
    elif op == "run_stage21":
        if mode == "refuse_run":
            refuse("hours[0]: bnd: crc32 mismatch"); continue
        hrs = []
        for i, h in enumerate(r["hours"]):
            for p, c in zip(h["bnd"]["spc_paths"], h["bnd"]["crc32s"]):
                assert "%08x" % (zlib.crc32(open(p, "rb").read()) & 0xFFFFFFFF) == c
            data = ("MAT:" + h["label"] + ":" + repr(h["wlev"])).encode()
            open(h["output"], "wb").write(data)
            crc = zlib.crc32(data) & 0xFFFFFFFF
            if mode == "bad_crc" and i == 0:
                crc ^= 1
            hrs.append({"hour": i, "label": h["label"], "g1": {"terminal": False}, "iterations": 7, "accur": 99.6,
                        "mat_crc32": "%08x" % crc, "mat_bytes": len(data), "output": h["output"], "tile_id": 0})
        reply(name=r["name"], hours=hrs, tiles_executed=1, graph_rebuilds=0)
    elif op == "unload_stage21":
        reply(name=r["name"])
    elif op == "stats":
        reply(jobs=1, errors=0)
    elif op == "shutdown":
        reply(); break
    else:
        refuse("unknown op")
'''


def write_mat(path, variables):
    """Minimal MAT-5 writer (single precision 2-D variables) for compare tests."""
    hdr = b"MATLAB 5.0 MAT-file, swg_batch test".ljust(116, b" ") + bytes(8) + struct.pack("<H", 0x0100) + b"IM"

    def el(dt, payload):
        return struct.pack("<II", dt, len(payload)) + payload + bytes((8 - len(payload) % 8) % 8)
    out = bytearray(hdr)
    for name, (ny, nx, vals) in variables.items():
        body = el(6, struct.pack("<II", 7, 0)) + el(5, struct.pack("<ii", ny, nx)) + el(1, name.encode())
        body += el(7, struct.pack(f"<{len(vals)}f", *vals))
        out += struct.pack("<II", 14, len(body)) + body
    with open(path, "wb") as f:
        f.write(out)


def validate_summary(tc, doc):
    """Strict structural checks of batch_summary.json."""
    tc.assertEqual(doc["format"], SUMMARY_FORMAT)
    tc.assertIs(doc["final"], True)
    for k in ("total", "passed", "failed", "skipped", "pending", "resumed"):
        tc.assertIs(type(doc[k]), int, k)
    tc.assertEqual(doc["pending"], 0)
    tc.assertEqual(doc["total"], len(doc["cases"]))
    tc.assertEqual(doc["passed"] + doc["failed"] + doc["skipped"], doc["total"])
    ids = [c["id"] for c in doc["cases"]]
    tc.assertEqual(len(ids), len(set(ids)))
    for c in doc["cases"]:
        for k in ("id", "status", "mode_used", "gpu_admitted", "slice", "fallback_reason", "advance_status", "wall_s",
                  "outputs_sha256", "error"):
            tc.assertIn(k, c)
        tc.assertIn(c["status"], ("passed", "failed", "skipped"))
        if c["status"] == "passed":
            tc.assertIn(c["mode_used"], ("cli", "serve"))
            tc.assertTrue(c["outputs_sha256"])
            tc.assertIsNone(c["error"])
            for h in c["outputs_sha256"].values():
                tc.assertRegex(h, r"^[0-9a-f]{64}$")
        else:
            tc.assertTrue(c["error"])


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="swg_batch_test_")
        self.addCleanup(shutil.rmtree, self.tmp)
        self.fake = self._exe("fake_swangpu", FAKE_SWANGPU)
        self.serve = self._exe("fake_serve", FAKE_SERVE)
        self.serve_log = os.path.join(self.tmp, "serve.log")
        self.env_keys = {"FAKE_TOOLS": _TOOLS, "FAKE_SERVE_LOG": self.serve_log}
        self._old = {k: os.environ.get(k) for k in list(self.env_keys) + ["FAKE_SERVE_MODE", "FAKE_FORCE_STATUS",
                                                                          "SWG_FALLBACK", "SWG_CAPSULE",
                                                                          "SWG_BACKEND"]}
        os.environ.update(self.env_keys)
        for k in ("FAKE_SERVE_MODE", "FAKE_FORCE_STATUS", "SWG_FALLBACK", "SWG_CAPSULE", "SWG_BACKEND"):
            os.environ.pop(k, None)
        self.addCleanup(self._restore)

    def _restore(self):
        for k, v in self._old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def _exe(self, name, text):
        p = os.path.join(self.tmp, name)
        with open(p, "w") as f:
            f.write(text.replace("#!/usr/bin/env python3", "#!" + PY + " -B", 1))
        os.chmod(p, os.stat(p).st_mode | stat.S_IXUSR)
        return p

    def write(self, rel, text):
        p = os.path.join(self.tmp, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as f:
            f.write(text)
        return p

    def cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def template_setup(self, rows_csv, template=TEMPLATE):
        self.write("tpl/bot.dat", "1 2 3\n")
        for nm in ("b1.spc", "b2.spc"):
            self.write("tpl/" + nm, SPEC2D)
        self.write("tpl/b1d.spc", SPEC1D)
        tpl = self.write("tpl/base.swn", template)
        mat = self.write("states.csv", rows_csv)
        return tpl, mat


# ===================================================================================================== lexer
class TestLexAndNumbers(Base):
    def test_lexer_comments_quotes_continuation(self):
        st = lex_swan("SET LEVEL 0.3 $ c $ NAUT ! tail\nWIND 10 &\n 270\nPROJ 'it''s' 'x';STOP\n$ all comment\n")
        self.assertEqual([t.text for t in st[0]], ["SET", "LEVEL", "0.3", "NAUT"])
        self.assertEqual([t.val for t in st[1]], ["WIND", 10, 270])
        self.assertEqual(st[2][1].val, "it's")
        self.assertEqual(st[3][0].val, "STOP")
        self.assertEqual(len(st), 4)

    def test_leesel_real_values(self):
        self.assertEqual(f32_bits(leesel_real("0.30")), 0x3E99999A)
        self.assertEqual(f32_bits(leesel_real("-0.45")), 0xBEE66666)
        self.assertEqual(leesel_real("12."), 12.0)
        self.assertEqual(leesel_real("7"), 7.0)
        self.assertEqual(f32_bits(leesel_real("1e-3")), f32_bits(f32(0.001)))
        for bad in ("1.2.3", "e5", "--1", ""):
            with self.assertRaises(BatchError):
                leesel_real(bad)

    def test_wdic_cartesian_and_nautical(self):
        d = swan_wdic(leesel_real("8.8"), False, f32(90.0))
        self.assertAlmostEqual(d, 8.8 * 3.141592653589793 / 180.0, places=6)
        n = swan_wdic(leesel_real("270"), True, f32(90.0))   # nautical 270 (from west) -> Cartesian 0
        self.assertEqual(n, 0.0)
        w = swan_wdic(leesel_real("200"), False, f32(90.0))   # wraps into (-pi, pi]
        self.assertLess(w, 0.0)


# ================================================================================================== templates
class TestTemplates(Base):
    def test_render_ok_and_refusals(self):
        self.assertEqual(render_template("A {{X}} {{ Y }}", {"X": 1, "Y": "b2.spc"}), "A 1 b2.spc")
        bad = [({"X": 1}, "unreplaced"), ({"X": 1, "Y": 2, "Z": 3}, "unknown"), ({"X": "a'b", "Y": 1}, "unsafe"),
               ({"X": "../x", "Y": 1}, "unsafe"), ({"X": "a/b", "Y": 1}, "unsafe"), ({"X": True, "Y": 1}, "number"),
               ({"X": float("nan"), "Y": 1}, "finite")]
        for vals, msg in bad:
            with self.assertRaises(BatchError) as cm:
                render_template("A {{X}} {{ Y }}", vals)
            self.assertIn(msg, str(cm.exception))
        with self.assertRaises(BatchError):
            render_template("A {{X}} {{Y-1}}", {"X": 1})

    def test_csv_and_json_matrix(self):
        tpl, mat = self.template_setup("id,LEVEL,U10,WDIR,BND\nc1,0.1,10,270,b1.spc\nc2,0.2,12,260,b2.spc\n")
        cases = expand_template(tpl, mat)
        self.assertEqual([c["id"] for c in cases], ["c1", "c2"])
        self.assertIn("SET LEVEL 0.2", cases[1]["deck_text"])
        js = self.write("states.json", '{"cases":[{"id":"j1","LEVEL":0.5,"U10":9,"WDIR":"10","BND":"b1.spc"}]}')
        cj = expand_template(tpl, js)
        self.assertIn("SET LEVEL 0.5", cj[0]["deck_text"])

    def test_matrix_refusals(self):
        tpl, _ = self.template_setup("id\n")
        for name, text, msg in (
                ("dup.csv", "id,LEVEL,U10,WDIR,BND\na,1,1,1,b1.spc\nA,1,1,1,b1.spc\n", "duplicate"),
                ("trav.csv", "id,LEVEL,U10,WDIR,BND\n../x,1,1,1,b1.spc\n", "unsafe case id"),
                ("slash.csv", "id,LEVEL,U10,WDIR,BND\na/b,1,1,1,b1.spc\n", "unsafe case id"),
                ("short.csv", "id,LEVEL,U10,WDIR,BND\na,1,1,1\n", "fields"),
                ("dupkey.json", '[{"id":"a","LEVEL":1,"LEVEL":2,"U10":1,"WDIR":1,"BND":"b1.spc"}]', "duplicate"),
                ("nan.json", '[{"id":"a","LEVEL":NaN,"U10":1,"WDIR":1,"BND":"b1.spc"}]', "non-finite")):
            p = self.write(name, text)
            with self.assertRaises(BatchError) as cm:
                expand_template(tpl, p)
            self.assertIn(msg, str(cm.exception), name)

    def test_cases_dir_and_manifest(self):
        self.write("cd/a/x.swn", "COMPUTE\n")
        self.write("cd/b/INPUT", "COMPUTE\n")
        self.write("cd/empty/readme.txt", "-")
        cases = discover_cases_dir(os.path.join(self.tmp, "cd"))
        self.assertEqual([(c["id"], c["deck_name"]) for c in cases], [("a", "x.swn"), ("b", "INPUT")])
        self.write("cd/c/one.swn", "COMPUTE\n")
        self.write("cd/c/two.swn", "COMPUTE\n")
        with self.assertRaises(BatchError) as cm:
            discover_cases_dir(os.path.join(self.tmp, "cd"))
        self.assertIn("ambiguous", str(cm.exception))
        m = self.write("m.json", '[{"id":"m1","dir":"cd/c","input":"two.swn"}]')
        self.assertEqual(load_manifest(m)[0]["deck_name"], "two.swn")
        m2 = self.write("m2.json", '[{"id":"m1","dir":"cd/c","inp":"two.swn"}]')
        with self.assertRaises(BatchError):
            load_manifest(m2)


# ================================================================================================ deck analysis
class TestDeckAnalysis(Base):
    def deck(self, **kw):
        vals = {"LEVEL": "0.3", "U10": "10", "WDIR": "8.8", "BND": "b1.spc"}
        vals.update(kw)
        return render_template(TEMPLATE, vals)

    def setUp(self):
        super().setUp()
        self.template_setup("id\n")
        self.d = os.path.join(self.tmp, "tpl")

    def test_servable_and_signature(self):
        a = analyze_deck(self.deck(), self.d)
        self.assertIsNone(a["serve_why"], a["serve_why"])
        self.assertEqual(a["block"], {"file": "out.mat", "qty": ["HS", "TM01", "DSPR"]})
        self.assertEqual(a["bnd_files"], ["b1.spc"])
        b = analyze_deck(self.deck(LEVEL="0.9", U10="17", WDIR="20", BND="b2.spc").replace("out.mat", "o2.mat"), self.d)
        self.assertEqual(a["signature"], b["signature"])
        self.write("tpl/b3.spc", SPEC2D.replace("   0.0000E+00   0.0000E+00", "   1.0000E+01   0.0000E+00"))
        d = analyze_deck(self.deck(BND="b3.spc"), self.d)
        self.assertIsNone(d["serve_why"])
        self.assertNotEqual(a["signature"], d["signature"])   # other boundary location -> other serve basin
        self.write("tpl/bot.dat", "9 9 9\n")
        c = analyze_deck(self.deck(), self.d)
        self.assertNotEqual(a["signature"], c["signature"])

    def test_unservable_decks(self):
        cases = [
            (self.deck(BND="b1d.spc"), "not a stationary 2-D"),
            (self.deck().replace("BOU SIDE W CCW CON FILE 'b1.spc' 1", "BOU SIDE W CCW CON PAR 1. 8. 270. 20."),
             "parametric"),
            (self.deck().replace("GEN3", "GEN3\nOBSTACLE TRANSM 0.5 LINE 1 2 3 4"), "OBSTACLE"),
            (self.deck().replace("COMPUTE", "TABLE 'COMPGRID' HEAD 'x.tab' HS\nCOMPUTE"), "TABLE"),
            (self.deck().replace("WIND 10 8.8", "INPGRID WIND 0. 0. 0. 1 1 1. 1.\nREADINP WIND 1. 'w.dat' 3 0 FREE"),
             "other than BOTTOM"),
            (self.deck().replace("LAYOUT 3 HS", "LAYOUT 3 XP HS"), "not a swg-serve ROI"),
            (self.deck().replace("MODE", "MODE").replace("SET LEVEL", "MODE NONSTAT\nSET LEVEL"), "NONSTATIONARY"),
            (self.deck().replace("SET LEVEL 0.3", "SET NOR 90. LEVEL 0.3"), "left over"),
        ]
        for text, msg in cases:
            a = analyze_deck(text, self.d)
            self.assertIsNotNone(a["serve_why"], msg)
            self.assertIn(msg, a["serve_why"])

    def test_case_forcing_nautical(self):
        a = analyze_deck(self.deck().replace("SET LEVEL 0.3", "SET LEVEL 0.3 NAUTICAL"), self.d)
        wlev, u10, wdic, dnorth = case_forcing(a)
        self.assertEqual(f32_bits(wlev), 0x3E99999A)
        self.assertEqual(u10, 10.0)
        self.assertEqual(wdic, swan_wdic(leesel_real("8.8"), True, f32(90.0)))
        self.assertEqual(dnorth, 90.0)


# ===================================================================================================== swanrun
class TestSwanrun(Base):
    def case(self, extra=""):
        d = os.path.join(self.tmp, "w")
        os.makedirs(d, exist_ok=True)
        self.write("w/c1.swn", extra + "PROJ 'x' '1'\nBLOCK 'COMPGRID' NOHEAD 'c1.mat' HS\nCOMPUTE\nSTOP\n")
        return d

    def test_success(self):
        d = self.case()
        rc_p = os.path.join(self.tmp, "r.json")
        code, rec = swanrun("c1", self.fake, d, json_receipt=rc_p)
        self.assertEqual(code, 0, rec)
        self.assertTrue(os.path.isfile(os.path.join(d, "c1.prt")))
        self.assertFalse(os.path.exists(os.path.join(d, "INPUT")))
        r = read_json_strict(rc_p)
        self.assertEqual(r["status"], "passed")
        self.assertEqual(r["advance_status"], 0)
        self.assertIs(r["gpu_admitted"], True)
        self.assertEqual(r["slice"], "m1pos")
        self.assertIn("c1.mat", r["outputs_sha256"])
        code, out, err = self.cli("swanrun", "-input", "c1", "--swangpu", self.fake, "--workdir", d, "--quiet")
        self.assertEqual(code, 0, err)
        self.assertIn("PASS", err)

    def test_missing_swn(self):
        d = self.case()
        code, rec = swanrun("nope", self.fake, d)
        self.assertEqual(code, 2)
        self.assertIn("missing input", rec["error"])

    def test_errfile_fatal(self):
        d = self.case("$ FAKE errfile=Severe_error\n")
        code, rec = swanrun("c1", self.fake, d)
        self.assertEqual(code, 1)
        self.assertEqual(rec["error_kind"], "swan_fatal")
        self.assertTrue(os.path.isfile(os.path.join(d, "c1.erf")))

    def test_warning_errfile_is_not_fatal(self):
        d = self.case("$ FAKE errfile=Warning\n")
        code, rec = swanrun("c1", self.fake, d)
        self.assertEqual(code, 0, rec)
        self.assertEqual(rec["errfile"], "c1.erf")

    def test_no_fallback_fail_closed(self):
        d = self.case("$ FAKE status=1\n")
        code, rec = swanrun("c1", self.fake, d, fallback="none")
        self.assertEqual(code, 4)
        self.assertEqual(rec["advance_status"], -4)
        code2, rec2 = swanrun("c1", self.fake, d, fallback="cpu")  # same deck with CPU fallback: passes, recorded
        self.assertEqual(code2, 0, rec2)
        self.assertEqual(rec2["advance_status"], 1)
        self.assertIs(rec2["gpu_admitted"], False)

    def test_unrelated_input_refused_and_force_restores(self):
        d = self.case()
        self.write("w/INPUT", "MY OWN INPUT\n")
        code, rec = swanrun("c1", self.fake, d)
        self.assertEqual(code, 2)
        self.assertIn("unrelated INPUT", rec["error"])
        with open(os.path.join(d, "INPUT")) as f:
            self.assertEqual(f.read(), "MY OWN INPUT\n")
        code, rec = swanrun("c1", self.fake, d, force=True)
        self.assertEqual(code, 0, rec)
        with open(os.path.join(d, "INPUT")) as f:
            self.assertEqual(f.read(), "MY OWN INPUT\n")

    def test_timeout_missing_norm_end_bad_record(self):
        code, rec = swanrun("c1", self.fake, self.case("$ FAKE sleep=5\n"), timeout_s=0.5)
        self.assertEqual(code, 3)
        code, rec = swanrun("c1", self.fake, self.case("$ FAKE norm_end=0\n"))
        self.assertEqual(code, 1)
        self.assertIn("norm_end", rec["error"])
        code, rec = swanrun("c1", self.fake, self.case("$ FAKE record=dupkey\n"))
        self.assertEqual(code, 1)
        self.assertIn("duplicate", rec["error"])
        code, rec = swanrun("c1", self.fake, self.case("$ FAKE record=none\n"))
        self.assertEqual(code, 1)
        self.assertEqual(rec["error_kind"], "record")
        code, rec = swanrun("c1", self.fake, self.case("$ FAKE rc=3\n"))
        self.assertEqual(code, 1)

    def test_stale_products_are_cleared(self):
        d = self.case("$ FAKE norm_end=0\n")
        self.write("w/norm_end", "stale\n")
        code, _ = swanrun("c1", self.fake, d)
        self.assertEqual(code, 1)

    def test_parse_run_record(self):
        p = self.write("r.jsonl", '{"type":"run"}\n{"type":"dispatch","n":1,"advance_status":false,"gpu_admitted":true}\n')
        with self.assertRaises(BatchError):
            parse_run_record(p)


# ======================================================================================================= run
class TestRun(Base):
    ROWS = "id,LEVEL,U10,WDIR,BND\nc1,0.1,10,270,b1.spc\nc2,0.25,12,260,b2.spc\nc3,0.4,14,250,b1.spc\n"

    def run_batch(self, *extra, rows=None, template=TEMPLATE):
        tpl, mat = self.template_setup(rows or self.ROWS, template)
        out = os.path.join(self.tmp, "out")
        return self.cli("run", "--template", tpl, "--matrix", mat, "--out-dir", out, "--swangpu", self.fake,
                        "--swg-serve", self.serve, *extra), out

    def summary(self, out):
        doc = read_json_strict(os.path.join(out, "batch_summary.json"))
        validate_summary(self, doc)
        return doc

    def test_cli_mode_jobs(self):
        (code, _o, err), out = self.run_batch("--mode", "cli", "--jobs", "2")
        self.assertEqual(code, 0, err)
        doc = self.summary(out)
        self.assertEqual((doc["passed"], doc["failed"]), (3, 0))
        self.assertTrue(all(c["mode_used"] == "cli" for c in doc["cases"]))
        self.assertFalse(os.path.exists(os.path.join(out, "c1", "bot.dat")) and
                         os.path.islink(os.path.join(out, "c1", "bot.dat")))
        self.assertTrue(os.path.isfile(os.path.join(out, "c1", "b1.spc")))

    def test_fault_isolation_and_fail_fast(self):
        tpl_bad = TEMPLATE.replace("$ swg-batch", "$ FAKE rc={{RC}}\n$ swg-batch")
        rows = "id,LEVEL,U10,WDIR,BND,RC\nc1,0.1,10,270,b1.spc,0\nc2,0.2,10,270,b1.spc,5\nc3,0.3,10,270,b1.spc,0\n"
        (code, _o, err), out = self.run_batch("--mode", "cli", rows=rows, template=tpl_bad)
        self.assertEqual(code, 1)
        doc = self.summary(out)
        st = {c["id"]: c["status"] for c in doc["cases"]}
        self.assertEqual(st, {"c1": "passed", "c2": "failed", "c3": "passed"})
        self.assertEqual(doc["cases"][1]["error_kind"], "swan_rc")
        shutil.rmtree(out)
        (code, _o, err), out = self.run_batch("--mode", "cli", "--fail-fast", rows=rows, template=tpl_bad)
        doc = self.summary(out)
        self.assertEqual(code, 1)
        self.assertEqual({c["id"]: c["status"] for c in doc["cases"]}["c3"], "skipped")

    def test_dry_run(self):
        (code, o, err), out = self.run_batch("--dry-run")
        self.assertEqual(code, 0, err)
        plan = loads_strict(o)
        self.assertEqual(plan["format"], "swg-batch-plan/1")
        self.assertEqual(len(plan["groups"]), 1)
        self.assertEqual([c["role"] for c in plan["cases"]], ["anchor", "served", "served"])
        self.assertFalse(os.path.exists(out))

    def test_resume_valid_and_tamper(self):
        (code, _o, err), out = self.run_batch("--mode", "cli")
        self.assertEqual(code, 0, err)
        (code, _o, err), out = self.run_batch("--mode", "cli", "--resume")
        doc = self.summary(out)
        self.assertEqual(doc["resumed"], 3)
        with open(os.path.join(out, "c2", "out.mat"), "ab") as f:
            f.write(b"x")
        rows = self.ROWS.replace("c3,0.4", "c3,0.45")
        (code, _o, err), out = self.run_batch("--mode", "cli", "--resume", rows=rows)
        doc = self.summary(out)
        res = {c["id"]: c["resumed"] for c in doc["cases"]}
        self.assertEqual(res, {"c1": True, "c2": False, "c3": False})
        self.assertEqual(doc["passed"], 3)
        # a failed receipt is never honoured
        rp = os.path.join(out, "c1", "swg_batch_case.json")
        r = read_json_strict(rp)
        r["status"] = "failed"
        with open(rp, "w") as f:
            f.write(__import__("json").dumps(r))
        (code, _o, err), out = self.run_batch("--mode", "cli", "--resume", rows=rows)
        self.assertIs({c["id"]: c["resumed"] for c in self.summary(out)["cases"]}["c1"], False)

    def test_cases_dir_and_manifest_cli(self):
        for cid in ("a", "b"):
            self.write(f"cases/{cid}/{cid}.swn", "PROJ 'x' '1'\nREADINP BOTTOM 1. 'bot.dat' 3 0 FREE\n"
                       f"BLOCK 'COMPGRID' NOHEAD '{cid}.mat' HS\nCOMPUTE\nSTOP\n")
            self.write(f"cases/{cid}/bot.dat", "1\n")
        out = os.path.join(self.tmp, "cases", "zz_out")   # out-dir inside the cases dir is never a case
        code, _o, err = self.cli("run", "--cases-dir", os.path.join(self.tmp, "cases"), "--out-dir", out,
                                 "--swangpu", self.fake, "--swg-serve", self.serve)
        self.assertEqual(code, 0, err)
        doc = self.summary(out)
        self.assertEqual([(c["id"], c["mode_used"]) for c in doc["cases"]], [("a", "cli"), ("b", "cli")])
        with open(os.path.join(out, "a", "INPUT")) as f:
            self.assertIn("COMPGRID", f.read())
        self.assertTrue(os.path.isfile(os.path.join(out, "b", "bot.dat")))
        m = self.write("m.csv", "id,dir,input\nm1,cases/a,a.swn\n")
        out2 = os.path.join(self.tmp, "out2")
        code, _o, err = self.cli("run", "--manifest", m, "--out-dir", out2, "--swangpu", self.fake, "--mode", "cli")
        self.assertEqual(code, 0, err)
        self.assertEqual(self.summary(out2)["passed"], 1)

    def test_foreign_case_dir_refused(self):
        os.makedirs(os.path.join(self.tmp, "out", "c1"))
        self.write("out/c1/precious.txt", "keep")
        (code, _o, err), out = self.run_batch("--mode", "cli")
        doc = self.summary(out)
        c1 = [c for c in doc["cases"] if c["id"] == "c1"][0]
        self.assertEqual(c1["status"], "failed")
        self.assertIn("refusing to replace", c1["error"])
        self.assertTrue(os.path.isfile(os.path.join(out, "c1", "precious.txt")))

    def test_serve_auto_roundtrip(self):
        (code, _o, err), out = self.run_batch("--mode", "auto", "--timeout", "60")
        self.assertEqual(code, 0, err)
        doc = self.summary(out)
        modes = {c["id"]: (c["mode_used"], c["role"]) for c in doc["cases"]}
        self.assertEqual(modes, {"c1": ("cli", "anchor"), "c2": ("serve", "served"), "c3": ("serve", "served")})
        with open(self.serve_log) as f:
            reqs = [loads_strict(ln) for ln in f]
        ops = [r["op"] for r in reqs]
        self.assertEqual(ops, ["hello", "load_stage21", "run_stage21", "unload_stage21", "stats", "shutdown"])
        load, run = reqs[1], reqs[2]
        self.assertIs(load["heterogeneous_wlev"], True)
        self.assertEqual(load["max_tile"], "auto")
        self.assertEqual(load["roi"], {"qty": ["HS", "TM01", "DSPR"]})
        for h, lvl in zip(run["hours"], ("0.25", "0.4")):
            self.assertEqual(set(h["wind"]), {"u10", "wdic"})          # uniform wind: never a raw "grid" payload
            self.assertNotIn("format", h["wind"])
            self.assertEqual(f32_bits(h["wlev"]), f32_bits(leesel_real(lvl)))
            self.assertEqual(len(h["bnd"]["crc32s"]), 1)
        self.assertEqual(doc["groups"][0]["status"], "passed")
        self.assertFalse(any(nm.endswith(".swgc") for nm in os.listdir(os.path.join(out, "c1"))))

    def test_serve_refusal_auto_falls_back_strict_fails(self):
        os.environ["FAKE_SERVE_MODE"] = "refuse_load"
        (code, _o, err), out = self.run_batch("--mode", "auto")
        self.assertEqual(code, 0, err)
        doc = self.summary(out)
        c2 = [c for c in doc["cases"] if c["id"] == "c2"][0]
        self.assertEqual(c2["mode_used"], "cli")
        self.assertIn("feature gate refused", c2["fallback_reason"])
        shutil.rmtree(out)
        (code, _o, err), out = self.run_batch("--mode", "serve")
        self.assertEqual(code, 1)
        doc = self.summary(out)
        self.assertEqual({c["id"]: c["status"] for c in doc["cases"]}, {"c1": "passed", "c2": "failed", "c3": "failed"})

    def test_serve_bad_crc_and_anchor_mismatch(self):
        os.environ["FAKE_SERVE_MODE"] = "bad_crc"
        (code, _o, err), out = self.run_batch("--mode", "serve")
        doc = self.summary(out)
        st = {c["id"]: c["status"] for c in doc["cases"]}
        self.assertEqual(st["c2"], "failed")
        self.assertIn("CRC", [c for c in doc["cases"] if c["id"] == "c2"][0]["error"])
        self.assertEqual(st["c3"], "passed")
        shutil.rmtree(out)
        os.unlink(self.serve_log)
        os.environ["FAKE_SERVE_MODE"] = "ok"
        tpl = TEMPLATE.replace("$ swg-batch", "$ FAKE capsule=badwlev\n$ swg-batch")
        (code, _o, err), out = self.run_batch("--mode", "auto", template=tpl)
        doc = self.summary(out)
        c3 = [c for c in doc["cases"] if c["id"] == "c3"][0]
        self.assertEqual(c3["mode_used"], "cli")
        self.assertIn("emulated WLEV", c3["fallback_reason"])
        self.assertFalse(os.path.exists(self.serve_log))

    def test_serve_strict_refuses_incompatible_plan(self):
        tpl = TEMPLATE.replace("GEN3", "GEN3\nOBSTACLE TRANSM 0.5 LINE 1 2 3 4")
        (code, _o, err), out = self.run_batch("--mode", "serve", template=tpl)
        self.assertEqual(code, 2)
        self.assertIn("outside the swg-serve batch contract", err)
        self.assertFalse(os.path.exists(out))

    def test_cpu_fallback_recorded(self):
        os.environ["FAKE_FORCE_STATUS"] = "1"
        (code, _o, err), out = self.run_batch("--mode", "cli")
        self.assertEqual(code, 0, err)
        c = self.summary(out)["cases"][0]
        self.assertEqual(c["advance_status"], 1)
        self.assertIs(c["gpu_admitted"], False)
        self.assertIn("obstacles.numobs", c["fallback_reason"])
        shutil.rmtree(out)
        (code, _o, err), out = self.run_batch("--mode", "cli", "--fallback", "none")
        self.assertEqual(code, 1)
        self.assertTrue(all(c["error_kind"] == "no_fallback" for c in self.summary(out)["cases"]))


# ============================================================================================ compare & capsule
class TestCompareCapsule(Base):
    def test_compare_bits(self):
        a, b = os.path.join(self.tmp, "a"), os.path.join(self.tmp, "b")
        os.makedirs(a)
        os.makedirs(b)
        write_mat(os.path.join(a, "x.mat"), {"Hsig": (1, 2, [1.0, 0.0]), "Xp": (1, 2, [0.0, 1.0])})
        write_mat(os.path.join(b, "x.mat"), {"Hsig": (1, 2, [1.0, 0.0])})
        self.assertEqual(compare_trees(a, b)["verdict"], "FAIL")             # Xp only in ref
        rep = compare_trees(a, b, allow_ref_extra_vars=True)
        self.assertEqual((rep["verdict"], rep["words_compared"]), ("PASS", 2))
        write_mat(os.path.join(b, "x.mat"), {"Hsig": (1, 2, [1.0, -0.0])})   # sign bit only
        rep = compare_trees(a, b, allow_ref_extra_vars=True)
        self.assertEqual((rep["verdict"], rep["bit_diffs"]), ("FAIL", 1))
        self.assertEqual(compare_trees(a, os.path.join(self.tmp, "a"))["verdict"], "PASS")

    def test_capsule_reader_crc(self):
        p = os.path.join(self.tmp, "c.swgc")
        os.environ["SWG_CAPSULE"] = os.path.join(self.tmp, "c")
        self.write("w/INPUT", "SET LEVEL 0.3\nCOMPUTE\n")
        code = __import__("subprocess").call([self.fake], cwd=os.path.join(self.tmp, "w"))
        self.assertEqual(code, 0)
        os.replace(os.path.join(self.tmp, "c.0001.swgc"), p)
        caps = read_capsule_scalars(p, {"WLEV"})
        self.assertEqual(struct.unpack("<f", caps["WLEV"][1])[0], f32(0.3))
        with open(p, "rb") as f:
            raw = bytearray(f.read())
        raw[100] ^= 1
        with open(p, "wb") as f:
            f.write(raw)
        with self.assertRaises(BatchError):
            read_capsule_scalars(p, {"WLEV"})

# ============================================================================== R2: Pass-1 Class A regressions
class TestR2DeckContract(Base):
    """A1 / A2 / A4 counterexamples of the Pass-1 review (each must refuse serve or split the group)."""

    def deck(self, **kw):
        vals = {"LEVEL": "0.3", "U10": "10", "WDIR": "8.8", "BND": "b1.spc"}
        vals.update(kw)
        return render_template(TEMPLATE, vals)

    def setUp(self):
        super().setUp()
        self.template_setup("id\n")
        self.d = os.path.join(self.tmp, "tpl")

    def an(self, text):
        return analyze_deck(text, self.d)

    def refused(self, text, msg):
        a = self.an(text)
        self.assertIsNotNone(a["serve_why"], msg)
        self.assertIn(msg, a["serve_why"])
        return a

    # ---------------------------------------------------------------- A1: '/' end-of-record + hidden commands
    def test_a1_slash_is_end_of_record(self):
        st = lex_swan("TEST 0 0 / FRICTION JONSWAP 0.038\nREADINP BOTTOM 1. 'sub/bot.dat' 3 0 FREE /\n")
        self.assertEqual([[t.text for t in x] for x in st],
                         [["TEST", "0", "0"], ["FRICTION", "JONSWAP", "0.038"],
                          ["READINP", "BOTTOM", "1.", "'sub/bot.dat'", "3", "0", "FREE"]])
        self.assertEqual(st[2][3].val, "sub/bot.dat")   # a '/' inside quotes is part of the string

    def test_a1_test_and_proj_slash_split_physics(self):
        base = self.deck()
        f1 = self.an(base.replace("FRICTION\n", "TEST 0 0 / FRICTION JONSWAP 0.038\n"))
        f2 = self.an(base.replace("FRICTION\n", "TEST 0 0 / FRICTION JONSWAP 0.067\n"))
        self.assertIsNone(f1["serve_why"], f1["serve_why"])
        self.assertNotEqual(f1["signature"], f2["signature"])          # never one serve group
        p1 = self.an(base.replace("PROJ 'T' '01'", "PROJ 'T' '01' / SET GRAV 1.0"))
        p2 = self.an(base.replace("PROJ 'T' '01'", "PROJ 'T' '01' / SET GRAV 20.0"))
        self.assertNotEqual(p1["signature"], p2["signature"])

    def test_a1_slash_hidden_output_obstacle_wind(self):
        a = self.refused(self.deck().replace("GEN3\n", "GEN3 / TABLE 'COMPGRID' HEAD 't.tab' HS\n"), "TABLE")
        self.assertIn("t.tab", a["outputs"])
        self.refused(self.deck().replace("GEN3\n", "GEN3 / OBSTACLE TRANSM 0.5 LINE 1 2 3 4\n"), "OBSTACLE")
        self.refused(self.deck(U10="25", WDIR="90").replace("GEN3\n", "GEN3 / WIND 10 270\n"), "more than one WIND")

    def test_a1_same_line_hidden_commands(self):
        base = self.deck()
        for old, new, msg in (
                ("FRICTION\n", "TEST 0 0 FRICTION JONSWAP 0.038\n", "TEST statement"),
                ("PROJ 'T' '01'", "PROJ 'T' '01' SET GRAV 1.0", "PROJECT statement"),
                ("GEN3\n", "GEN3 TABLE 'COMPGRID' HEAD 't.tab' HS\n", "keyword TABLE"),
                ("GEN3\n", "GEN3 OBSTACLE TRANSM 0.5 LINE 1 2 3 4\n", "keyword OBSTACLE"),
                ("FRICTION\n", "FRICTION JON 0.038 SET LEVEL 0.9\n", "keyword SET"),
                ("BREAKING\n", "BREAKING WIND 25 90\n", "keyword WIND"),
                ("GEN3\n", "GEN3 TAB 'COMPGRID' 't.tab' HS\n", "keyword TAB"),
                ("SET LEVEL 0.3", "SET LEVEL 0.3 BLOCK 'COMPGRID' 'x.mat' HS", "left over"),
                ("WIND 10 8.8", "WIND 10 8.8 SET NAUT", "left over")):
            self.refused(base.replace(old, new), msg)
        ok = self.an(base.replace("BREAKING\n", "BREAKING\nNUM STOPC 0.005 0.01 0.005 99.5 STAT 30\nOFF QUAD\n"))
        self.assertIsNone(ok["serve_why"], ok["serve_why"])            # option keywords are not hidden commands

    # ---------------------------------------------------------------- A2: SET order vs WIND, duplicate SET items
    def test_a2_set_naut_after_wind_refused(self):
        tpl = TEMPLATE.replace("SET LEVEL {{LEVEL}}\n", "").replace("WIND {{U10}} {{WDIR}}\n",
                                                                     "WIND {{U10}} {{WDIR}}\nSET LEVEL {{LEVEL}} NAUTICAL\n")
        for wdir in ("135", "270"):   # 135 is the DEGCNV fixed point that let the old anchor check pass bit-exactly
            a = self.an(render_template(tpl, {"LEVEL": "0.3", "U10": "10", "WDIR": wdir, "BND": "b1.spc"}))
            self.assertIsNotNone(a["serve_why"])
            self.assertIn("SET NAUT/CART/NOR after WIND", a["serve_why"])
        tpl2 = TEMPLATE.replace("SET LEVEL {{LEVEL}}\n", "SET NAUT\n").replace(
            "WIND {{U10}} {{WDIR}}\n", "WIND {{U10}} {{WDIR}}\nSET LEVEL {{LEVEL}}\n")
        b = self.an(render_template(tpl2, {"LEVEL": "0.3", "U10": "10", "WDIR": "270", "BND": "b1.spc"}))
        self.assertIsNone(b["serve_why"], b["serve_why"])               # only LEVEL after WIND: allowed
        _wl, _u, wdic, _dn = case_forcing(b)
        self.assertEqual(f32_bits(wdic), f32_bits(swan_wdic(leesel_real("270"), True, f32(90.0))))
        self.assertEqual(wdic, 0.0)                                     # nautical 270 -> Cartesian 0 rad

    def test_a2_set_fixed_order_and_duplicates(self):
        self.refused(self.deck().replace("SET LEVEL 0.3", "SET LEVEL 0.3 LEVEL 0.3"), "left over")
        a1 = self.an(self.deck().replace("SET LEVEL 0.3", "SET LEVEL 0.3 LEVEL 0.3"))
        a2 = self.an(self.deck().replace("SET LEVEL 0.3", "SET LEVEL 0.3 LEVEL 0.9"))
        self.assertIsNotNone(a1["serve_why"])
        self.assertIsNotNone(a2["serve_why"])
        self.refused(self.deck().replace("SET LEVEL 0.3", "SET NAUT LEVEL 0.3"), "left over")
        self.refused(self.deck().replace("SET LEVEL 0.3", "SET LEVEL 0.3 NAUT CART"), "left over")
        self.refused(self.deck().replace("SET LEVEL 0.3", "SET LEVEL 0.3 NOR 90 NOR 80"), "left over")
        self.refused(self.deck().replace("SET LEVEL 0.3", "SET LEVEL 0.3 MAXMES 2.5"), "no valid number")
        p = self.an(self.deck().replace("SET LEVEL 0.3", "SET 0.3 85. NAUTICAL"))   # positional LEVEL, NOR
        self.assertIsNone(p["serve_why"], p["serve_why"])
        self.assertEqual((p["level"], p["nor"], p["bnaut"]), ("0.3", "85.", True))
        self.assertEqual(f32_bits(case_forcing(p)[3]), f32_bits(f32(85.0)))

    def test_a2_wind_fixed_order(self):
        self.assertIsNone(self.an(self.deck().replace("WIND 10 8.8", "WIND VEL=10 DIR=8.8"))["serve_why"])
        self.refused(self.deck().replace("WIND 10 8.8", "WIND DIR 8.8 VEL 10"), "required item VEL")
        self.refused(self.deck().replace("WIND 10 8.8", "WIND 10 8.8 2.0"), "ASTD")
        self.refused(self.deck().replace("WIND 10 8.8", "WIND 10"), "required item DIR")

    # ---------------------------------------------------------------- A4: TEST outputs, READINP SERIES, .Mat
    def test_a4_test_output_files_refused(self):
        self.refused(self.deck().replace("FRICTION\n", "FRICTION\nTEST 1 0 POINTS IJ 5 5 PAR 'diag.par' "
                                         "S1D 'diag.s1d' S2D 'diag.s2d'\n"), "TEST statement")
        self.refused(self.deck().replace("FRICTION\n", "FRICTION\nTEST 30\n"), "TEST statement")
        ok = self.an(self.deck().replace("FRICTION\n", "FRICTION\nTEST 1 0\n"))
        self.assertIsNone(ok["serve_why"], ok["serve_why"])

    def test_a4_readinp_series_refused(self):
        self.write("tpl/bot.list", "bot.dat\n")
        self.refused(self.deck().replace("READINP BOTTOM 1. 'bot.dat' 3 0 FREE",
                                         "READINP BOTTOM 1. SERIES 'bot.list' 3 0 FREE"), "SERIES")

    def test_a4_block_mat_case_sensitive(self):
        self.refused(self.deck().replace("'out.mat'", "'out.Mat'"), "*.mat / *.MAT")
        self.refused(self.deck().replace("'out.mat'", "'out.mAT'"), "*.mat / *.MAT")
        up = self.an(self.deck().replace("'out.mat'", "'out.MAT'"))
        self.assertIsNone(up["serve_why"], up["serve_why"])


class TestR2Resume(Base):
    """A3: resume is bound to the effective backend / fallback (incl. inherited env), both binaries and --mode."""
    ROWS = TestRun.ROWS

    def run_batch(self, *extra, serve=None):
        tpl, mat = self.template_setup(self.ROWS)
        out = os.path.join(self.tmp, "out")
        return self.cli("run", "--template", tpl, "--matrix", mat, "--out-dir", out, "--swangpu", self.fake,
                        "--swg-serve", serve or self.serve, *extra), out

    def summary(self, out):
        doc = read_json_strict(os.path.join(out, "batch_summary.json"))
        validate_summary(self, doc)
        return doc

    def test_a3_env_fallback_change_invalidates(self):
        os.environ["FAKE_FORCE_STATUS"] = "1"
        os.environ["SWG_FALLBACK"] = "cpu"
        (code, _o, err), out = self.run_batch("--mode", "cli")
        self.assertEqual(code, 0, err)
        doc = self.summary(out)
        self.assertEqual(doc["fallback_effective"], "cpu")
        self.assertTrue(all(c["advance_status"] == 1 for c in doc["cases"]))
        os.environ["SWG_FALLBACK"] = "none"
        (code, _o, err), out = self.run_batch("--mode", "cli", "--resume")
        doc = self.summary(out)
        self.assertEqual(code, 1)
        self.assertEqual(doc["resumed"], 0)
        self.assertTrue(all(c["error_kind"] == "no_fallback" for c in doc["cases"]))

    def test_a3_env_backend_change_invalidates(self):
        (code, _o, err), out = self.run_batch("--mode", "cli")
        self.assertEqual(code, 0, err)
        os.environ["SWG_BACKEND"] = "cpu"
        (code, _o, err), out = self.run_batch("--mode", "cli", "--resume")
        self.assertEqual(code, 0, err)
        self.assertEqual(self.summary(out)["resumed"], 0)
        (code, _o, err), out = self.run_batch("--mode", "cli", "--resume")
        self.assertEqual(self.summary(out)["resumed"], 3)              # same effective env: resumed

    def test_a3_serve_binary_change_invalidates(self):
        (code, _o, err), out = self.run_batch("--mode", "auto")
        self.assertEqual(code, 0, err)
        (code, _o, err), out = self.run_batch("--mode", "auto", "--resume")
        self.assertEqual(self.summary(out)["resumed"], 3)
        with open(self.serve, "a") as f:
            f.write("# rebuilt\n")
        (code, _o, err), out = self.run_batch("--mode", "auto", "--resume")
        self.assertEqual(code, 0, err)
        self.assertEqual(self.summary(out)["resumed"], 0)

    def test_a3_mode_switch_invalidates(self):
        (code, _o, err), out = self.run_batch("--mode", "cli")
        self.assertEqual(code, 0, err)
        (code, _o, err), out = self.run_batch("--mode", "serve", "--resume")
        doc = self.summary(out)
        self.assertEqual(doc["resumed"], 0)
        self.assertEqual({c["id"]: c["mode_used"] for c in doc["cases"]}, {"c1": "cli", "c2": "serve", "c3": "serve"})
        (code, _o, err), out = self.run_batch("--mode", "auto")
        (code, _o, err), out = self.run_batch("--mode", "cli", "--resume")
        doc = self.summary(out)
        self.assertEqual(doc["resumed"], 0)
        self.assertTrue(all(c["mode_used"] == "cli" for c in doc["cases"]))

    def test_a3_receipt_binding_and_unsafe_output_key(self):
        from swg_batch import runner
        r = {"mode_used": "cli", "role": "anchor", "gpu_admitted": False}
        self.assertFalse(runner.mode_compatible("serve", r))
        self.assertTrue(runner.mode_compatible("serve", dict(r, gpu_admitted=True)))
        self.assertFalse(runner.mode_compatible("cli", dict(r, mode_used="serve")))
        (code, _o, err), out = self.run_batch("--mode", "cli")
        rp = os.path.join(out, "c1", "swg_batch_case.json")
        rec = read_json_strict(rp)
        self.assertEqual(rec["format"], "swg-batch-case/2")
        for k in ("swangpu_sha256", "swg_serve_sha256", "backend_effective", "fallback_effective", "mode_requested"):
            self.assertIn(k, rec)
        rec["outputs_sha256"] = {"../escape.mat": "0" * 64}
        with open(rp, "w") as f:
            f.write(__import__("json").dumps(rec))
        (code, _o, err), out = self.run_batch("--mode", "cli", "--resume")
        self.assertIs({c["id"]: c["resumed"] for c in self.summary(out)["cases"]}["c1"], False)


class TestR2Hardening(Base):
    """The six non-blocking Pass-1 hardening notes."""

    def test_h1_one_column_spc_location(self):
        self.template_setup("id\n")
        self.write("tpl/b1.spc", SPEC2D.replace("   0.0000E+00   0.0000E+00", "   0.0000E+00"))
        a = analyze_deck(render_template(TEMPLATE, {"LEVEL": "0.3", "U10": "10", "WDIR": "8.8", "BND": "b1.spc"}),
                         os.path.join(self.tmp, "tpl"))
        self.assertIn("malformed LOCATIONS", a["serve_why"])

    def test_h2_missing_receipt_and_summary_parents_created(self):
        self.write("w/c1.swn", "PROJ 'x' '1'\nBLOCK 'COMPGRID' NOHEAD 'c1.mat' HS\nCOMPUTE\nSTOP\n")
        rc_p = os.path.join(self.tmp, "new", "deep", "r.json")
        code, _o, err = self.cli("swanrun", "-input", "c1", "--swangpu", self.fake, "--workdir",
                                 os.path.join(self.tmp, "w"), "--json-receipt", rc_p)
        self.assertEqual(code, 0, err)
        self.assertEqual(read_json_strict(rc_p)["status"], "passed")
        tpl, mat = self.template_setup(TestRun.ROWS)
        summ = os.path.join(self.tmp, "sum", "nested", "s.json")
        code, _o, err = self.cli("run", "--template", tpl, "--matrix", mat, "--out-dir", os.path.join(self.tmp, "o"),
                                 "--swangpu", self.fake, "--mode", "cli", "--summary", summ)
        self.assertEqual(code, 0, err)
        self.assertIs(read_json_strict(summ)["final"], True)
        blocker = self.write("file_not_dir", "x")
        code, rec = swanrun("c1", self.fake, os.path.join(self.tmp, "w"), json_receipt=os.path.join(blocker, "r.json"))
        self.assertEqual(code, 1)                                       # receipt unwritable: never a silent PASS
        self.assertIn("cannot write --json-receipt", rec["error"])

    def test_h3_served_backend_is_reported_backend(self):
        tpl, mat = self.template_setup(TestRun.ROWS)
        out = os.path.join(self.tmp, "out")
        code, _o, err = self.cli("run", "--template", tpl, "--matrix", mat, "--out-dir", out, "--swangpu", self.fake,
                                 "--swg-serve", self.serve)
        self.assertEqual(code, 0, err)
        doc = read_json_strict(os.path.join(out, "batch_summary.json"))
        served = [c for c in doc["cases"] if c["mode_used"] == "serve"]
        self.assertEqual(len(served), 2)
        self.assertTrue(all(c["backend"] == "cuda" for c in served), served)

    def test_h3b_fallback_none_refuses_unvalidated_serve_admission(self):
        os.environ["FAKE_SERVE_MODE"] = "implemented"
        tpl, mat = self.template_setup(TestRun.ROWS)
        out = os.path.join(self.tmp, "out")
        code, _o, err = self.cli("run", "--template", tpl, "--matrix", mat, "--out-dir", out, "--swangpu", self.fake,
                                 "--swg-serve", self.serve, "--fallback", "none")
        self.assertEqual(code, 0, err)
        doc = read_json_strict(os.path.join(out, "batch_summary.json"))
        self.assertTrue(all(c["mode_used"] == "cli" for c in doc["cases"]))
        self.assertIn("SWG_FALLBACK=none", [c for c in doc["cases"] if c["id"] == "c2"][0]["fallback_reason"])

    def test_h4_json_matrix_id_types(self):
        tpl = self.write("t/base.swn", "SET LEVEL {{L}}\n")
        for bad in ("true", "null", "false", "1.5", "[1]"):
            m = self.write("m.json", '[{"id": %s, "L": 1}]' % bad)
            with self.assertRaises(BatchError, msg=bad):
                expand_template(tpl, m)
        m = self.write("m.json", '[{"id": 7, "L": 1}]')
        self.assertEqual(expand_template(tpl, m)[0]["id"], "7")

    def test_h5_concurrent_atomic_writes_and_ctrl_c_summary(self):
        import threading
        from swg_batch import runner
        from swg_batch.swanrun import atomic_write_json
        p = os.path.join(self.tmp, "s.json")
        errs = []

        def w(k):
            try:
                for j in range(30):
                    atomic_write_json(p, {"k": k, "j": j})
            except Exception as e:  # noqa: BLE001 - collected and asserted below
                errs.append(e)
        ts = [threading.Thread(target=w, args=(k,)) for k in range(6)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        self.assertEqual(errs, [])
        self.assertEqual(sorted(read_json_strict(p)), ["j", "k"])
        self.assertEqual([nm for nm in os.listdir(self.tmp) if ".tmp." in nm], [])
        tpl, mat = self.template_setup(TestRun.ROWS)
        out = os.path.join(self.tmp, "out")
        orig = runner.Batch.execute

        def interrupted(batch):
            with batch.lock:   # interrupted while holding the (re-entrant) lock: the handler must not deadlock
                raise KeyboardInterrupt
        runner.Batch.execute = interrupted
        try:
            with self.assertRaises(KeyboardInterrupt):
                self.cli("run", "--template", tpl, "--matrix", mat, "--out-dir", out, "--swangpu", self.fake,
                         "--mode", "cli")
        finally:
            runner.Batch.execute = orig
        doc = read_json_strict(os.path.join(out, "batch_summary.json"))
        self.assertIs(doc["final"], False)
        self.assertEqual(doc["pending"], 3)

    def test_h6_compare_file_sets_and_serve_client_close(self):
        a, b = os.path.join(self.tmp, "a"), os.path.join(self.tmp, "b")
        os.makedirs(a)
        os.makedirs(b)
        for d in (a, b):
            write_mat(os.path.join(d, "x.mat"), {"Hsig": (1, 2, [1.0, 0.0])})
        write_mat(os.path.join(a, "y.mat"), {"Hsig": (1, 2, [1.0, 0.0])})
        rep = compare_trees(a, b)
        self.assertEqual((rep["verdict"], rep["files_only_ref"]), ("FAIL", ["y.mat"]))
        self.assertEqual(compare_trees(a, b, allow_ref_extra_files=True)["verdict"], "PASS")
        rep = compare_trees(b, a, allow_ref_extra_files=True)            # extra file only in TEST: always FAIL
        self.assertEqual((rep["verdict"], rep["files_only_test"]), ("FAIL", ["y.mat"]))
        code, _o, _e = self.cli("compare", a, b)
        self.assertEqual(code, 1)
        code, _o, _e = self.cli("compare", a, b, "--allow-ref-extra-files", "--json", os.path.join(self.tmp, "j", "c.json"))
        self.assertEqual(code, 0)
        from swg_batch.runner import ServeClient
        sc = ServeClient(self.serve, "auto", self.tmp, os.path.join(self.tmp, "serve.err"), 30)
        self.assertEqual(sc.request({"op": "hello"}, 30)["backend"], "cuda")
        sc.request({"op": "shutdown"}, 30)
        sc.close(expect_exit=True)
        self.assertTrue(sc.proc.stdout.closed)
        self.assertFalse(sc.reader.is_alive())

    def test_h7_env_swg_backend_honored_by_serve_argv_backend_and_resume(self):
        """Critique #12 #4: SWG_BACKEND=cpu set via env WITHOUT --backend must launch swg-serve --backend cpu,
        report actual backend 'cpu', and bind backend_effective == 'cpu' in both initial and resumed receipts."""
        argv_log = os.path.join(self.tmp, "serve_argv.jsonl")
        old_argv_log = os.environ.get("FAKE_SERVE_ARGV_LOG")
        os.environ["FAKE_SERVE_ARGV_LOG"] = argv_log
        try:
            os.environ["SWG_BACKEND"] = "cpu"
            tpl, mat = self.template_setup(TestRun.ROWS)
            out = os.path.join(self.tmp, "out_env_cpu")
            code, _o, err = self.cli("run", "--template", tpl, "--matrix", mat, "--out-dir", out,
                                     "--swangpu", self.fake, "--swg-serve", self.serve, "--mode", "serve")
            self.assertEqual(code, 0, err)
            # 1. Server argv actually received --backend cpu (not auto!)
            with open(argv_log, encoding="utf-8") as af:
                argvs = [loads_strict(ln) for ln in af.read().splitlines() if ln.strip()]
            self.assertEqual(len(argvs), 1)
            self.assertEqual(argvs[0][:2], ["--backend", "cpu"])
            # 2. Reported backend in summary and every case receipt is 'cpu'
            doc = read_json_strict(os.path.join(out, "batch_summary.json"))
            self.assertIsNone(doc["backend"])
            self.assertEqual(doc["backend_effective"], "cpu")
            served = [c for c in doc["cases"] if c["mode_used"] == "serve"]
            self.assertEqual(len(served), 2)
            self.assertTrue(all(c["backend"] == "cpu" for c in doc["cases"]), doc["cases"])
            for cid in ("c1", "c2", "c3"):
                rec = read_json_strict(os.path.join(out, cid, "swg_batch_case.json"))
                self.assertEqual(rec["backend_effective"], "cpu")
                self.assertEqual(rec["backend"], "cpu")
            # 3. Resume under the same SWG_BACKEND=cpu reuses all 3 cases without relaunching swg-serve
            code, _o, err = self.cli("run", "--template", tpl, "--matrix", mat, "--out-dir", out,
                                     "--swangpu", self.fake, "--swg-serve", self.serve, "--mode", "serve", "--resume")
            self.assertEqual(code, 0, err)
            doc2 = read_json_strict(os.path.join(out, "batch_summary.json"))
            self.assertEqual(doc2["resumed"], 3)
            self.assertEqual(doc2["backend_effective"], "cpu")
            self.assertTrue(all(c["backend"] == "cpu" for c in doc2["cases"]), doc2["cases"])
            for cid in ("c1", "c2", "c3"):
                rec = read_json_strict(os.path.join(out, cid, "swg_batch_case.json"))
                self.assertEqual(rec["backend_effective"], "cpu")
                self.assertEqual(rec["backend"], "cpu")
            with open(argv_log, encoding="utf-8") as af:
                argvs_after = [loads_strict(ln) for ln in af.read().splitlines() if ln.strip()]
            self.assertEqual(len(argvs_after), 1)  # no new server launched on clean resume
            # 4. Switching SWG_BACKEND=cuda invalidates resume and launches --backend cuda
            os.environ["SWG_BACKEND"] = "cuda"
            code, _o, err = self.cli("run", "--template", tpl, "--matrix", mat, "--out-dir", out,
                                     "--swangpu", self.fake, "--swg-serve", self.serve, "--mode", "serve", "--resume")
            self.assertEqual(code, 0, err)
            doc3 = read_json_strict(os.path.join(out, "batch_summary.json"))
            self.assertEqual(doc3["resumed"], 0)
            self.assertEqual(doc3["backend_effective"], "cuda")
            self.assertTrue(all(c["backend"] == "cuda" for c in doc3["cases"]), doc3["cases"])
            with open(argv_log, encoding="utf-8") as af:
                argvs_cuda = [loads_strict(ln) for ln in af.read().splitlines() if ln.strip()]
            self.assertEqual(len(argvs_cuda), 2)
            self.assertEqual(argvs_cuda[1][:2], ["--backend", "cuda"])
        finally:
            if old_argv_log is None:
                os.environ.pop("FAKE_SERVE_ARGV_LOG", None)
            else:
                os.environ["FAKE_SERVE_ARGV_LOG"] = old_argv_log


if __name__ == "__main__":
    unittest.main()
