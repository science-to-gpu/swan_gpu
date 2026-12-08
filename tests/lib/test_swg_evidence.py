"""Unit tests of tests/lib/swg_evidence.py, the tamper corpus tests/lib/tamper_corpus.py and scripts/agent/pre_critic.sh
(lane m2-evidence-lib, pre-registered gate).  Standard library only.  Run from the repository root:

    python3 -I -B -m unittest discover -v -s tests/lib -t . -p test_swg_evidence.py

(`python3 -I -m unittest tests/lib/test_swg_evidence.py` cannot import the `tests` package under -I since Python 3.11:
-I implies -P, so the current directory is not on sys.path; `discover -t .` puts the top-level directory there.)
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest

from tests.lib import swg_evidence as E
from tests.lib import tamper_corpus as T

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PRE_CRITIC = os.path.join(ROOT, "scripts", "agent", "pre_critic.sh")


def _env():
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GIT_", "PYTHON"))}
    env["LC_ALL"] = "C"
    return env


def run_pre_critic(args, cwd=None, timeout=120):
    p = subprocess.run(["bash", PRE_CRITIC, "--no-selftest"] + list(args), cwd=cwd or ROOT, env=_env(),
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout)
    return p.returncode, p.stdout


class Isolation(unittest.TestCase):
    def test_no_numpy_in_this_process(self):
        self.assertNotIn("numpy", sys.modules)

    def test_isolated_import_is_stdlib_only(self):
        code = ("import sys; sys.path.insert(0, sys.argv[1]); import tests.lib.swg_evidence, tests.lib.tamper_corpus; "
                "bad = sorted(m for m in sys.modules if m.split('.')[0] in ('numpy', 'pandas', 'scipy', 'yaml')); "
                "print('BAD' if bad else 'CLEAN', bad)")
        p = subprocess.run([sys.executable, "-I", "-B", "-c", code, ROOT], env=_env(), stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True, timeout=60)
        self.assertEqual(p.returncode, 0, p.stdout)
        self.assertTrue(p.stdout.startswith("CLEAN"), p.stdout)

    def test_library_has_no_third_party_imports(self):
        for mod in (E, T):
            with open(mod.__file__, encoding="utf-8") as f:
                src = f.read()
            for name in re.findall(r"(?m)^\s*(?:import|from)\s+([A-Za-z_][\w.]*)", src):
                self.assertIn(name.split(".")[0], sys.stdlib_module_names | {"tests"}, f"{mod.__name__}: {name}")


class Corpus(unittest.TestCase):
    def test_every_tamper_rejected_every_control_accepted(self):
        rep = T.replay(E)
        self.assertEqual(rep["survivors"], [])
        self.assertEqual(rep["controls_failed"], [])
        self.assertEqual(rep["crashes"], [])
        self.assertEqual(rep["killed"], rep["total"])
        self.assertGreaterEqual(rep["total"], 200)
        self.assertGreaterEqual(rep["controls_total"], 40)

    def test_corpus_is_well_formed(self):
        names = [v.name for v in T.TAMPERS] + [v.name for v in T.CONTROLS]
        self.assertEqual(len(names), len(set(names)), "duplicate vector names")
        lint_names = [c.name for c in T.LINT_TAMPERS + T.LINT_CONTROLS]
        self.assertEqual(len(lint_names), len(set(lint_names)))
        for v in T.TAMPERS + T.CONTROLS:
            self.assertIn(v.helper, T.REJECT_MODE, v.name)
            self.assertTrue(hasattr(E, v.helper), v.name)
            self.assertTrue(v.source, v.name)
        rules = set(E.LINT_RULES) | {"bash-n"}
        for c in T.LINT_TAMPERS:
            self.assertIn(c.rule, rules, c.name)
        self.assertEqual({c.rule for c in T.LINT_TAMPERS} - {"bash-n"}, set(E.LINT_RULES), "a lint rule has no tamper")

    def test_every_reject_helper_has_tampers(self):
        have = {v.helper for v in T.TAMPERS}
        self.assertEqual(set(T.REJECT_MODE) - have, set())

    def test_naive_implementations_are_caught(self):
        """Fail-first: the historical (pre-fix) implementations survive part of the corpus, so the corpus bites."""
        def naive_loads(t):                                  # json.loads with parse_constant only (cr-b5-block trap 4)
            return json.loads(t, parse_constant=float)  # pre_critic: allow(raw-json-load)

        def naive_ptx(rc, out, err, allow_host_only=False):  # counts "PTX file" anywhere, ignores rc
            return len(re.findall("PTX file", out + err))

        def naive_ctest(text, required_min=None, expected_total=None, require_test_lines=False):
            m = re.search(r"(\d+)% tests passed, (\d+) tests failed out of (\d+)", text or "")
            if not m or m.group(2) != "0":
                raise ValueError("fail")
            return {"pct": 100, "failed": 0, "total": int(m.group(3)), "line": m.group(0)}

        def naive_cpu(spec, max_cpu=None):
            return tuple(sorted(int(x) for x in spec.split(",") if x))

        def naive_names(found, expected):
            return [] if set(found) == set(expected) else ["differ"]

        naive = {
            "loads_strict": naive_loads,
            "is_exact_int": lambda x: isinstance(x, int),  # pre_critic: allow(isinstance-int-bool)
            "is_exact_num": lambda x: isinstance(x, (int, float)),  # pre_critic: allow(isinstance-int-bool)
            "exact_equal": lambda a, b: a == b,
            "run_json_ok": lambda d: bool(d) and d.get("exit_code") == 0 and bool(d.get("norm_end")),
            "parse_cuobjdump_lptx": naive_ptx,
            "parse_ctest_summary": naive_ctest,
            "parse_cpu_list": naive_cpu,
            "check_exact_names": naive_names,
            "is_hex64": lambda x: bool(re.match(r"[0-9a-fA-F]{64}$", x)) if isinstance(x, str) else False,
        }
        for helper, fn in naive.items():
            rep = T.replay(E, impl={helper: fn}, helpers={helper})
            self.assertGreater(len(rep["survivors"]) + len(rep["controls_failed"]), 0, f"naive {helper} not caught")

    def test_lint_vectors(self):
        for c in T.LINT_TAMPERS + T.LINT_CONTROLS:
            if c.rule == "bash-n":
                continue
            f = E.lint_python_source if c.kind == "python" else E.lint_shell_source
            got = {r for _, r, _ in f(c.source)}
            want = {c.rule} if c.rule else set()
            self.assertEqual(got, want, f"{c.name}: {f(c.source)}")


class StrictJSON(unittest.TestCase):
    def test_load_strict_file_and_bytes(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "g.json")
            with open(p, "wb") as f:
                f.write(b'{"verdict":"PASS","n":1}')
            self.assertEqual(E.load_strict(p), {"verdict": "PASS", "n": 1})
            doc, raw = E.load_strict_bytes(p)
            self.assertEqual(raw, b'{"verdict":"PASS","n":1}')
            self.assertEqual(E.try_load_strict(p), (doc, None))
            with open(p, "wb") as f:
                f.write(b'{"verdict":"FAIL","verdict":"PASS"}')
            with self.assertRaises(E.StrictJSONError):
                E.load_strict(p)
            doc, why = E.try_load_strict(p)
            self.assertIsNone(doc)
            self.assertIn("duplicate", why)
            doc, why = E.try_load_strict(os.path.join(d, "missing.json"))
            self.assertIsNone(doc)
            self.assertIn("FileNotFoundError", why)
            with self.assertRaises(FileNotFoundError):
                E.load_strict(os.path.join(d, "missing.json"))

    def test_error_hierarchy(self):
        self.assertTrue(issubclass(E.StrictJSONError, E.EvidenceError))
        self.assertTrue(issubclass(E.StrictKVError, E.EvidenceError))
        self.assertTrue(issubclass(E.EvidenceError, ValueError))

    def test_ints_stay_exact(self):
        d = E.loads_strict('{"a": 1, "b": 1.0}')
        self.assertIs(type(d["a"]), int)
        self.assertIs(type(d["b"]), float)

    def test_canonical_bytes_stable(self):
        self.assertEqual(E.canonical_json_bytes({"b": [1, 2.5], "a": "°"}), '{"a":"°","b":[1,2.5]}'.encode())


class KV(unittest.TestCase):
    def test_path_vs_text(self):
        import pathlib
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "pin.txt")
            with open(p, "w") as f:
                f.write("exe_sha256: abc\n")
            self.assertEqual(E.parse_kv_strict(pathlib.Path(p)), {"exe_sha256": "abc"})
            self.assertEqual(E.load_kv_strict(p), {"exe_sha256": "abc"})
            with self.assertRaises(E.StrictKVError):     # a str is content, never silently a path
                E.parse_kv_strict(p)

    def test_repo_oracle_pin_parses(self):
        pin = os.path.join(ROOT, "cmake", "oracle_pin.txt")
        if not os.path.exists(pin):
            self.skipTest("no cmake/oracle_pin.txt in this checkout")
        d = E.load_kv_strict(pin)
        self.assertTrue(E.is_hex64(d.get("exe_sha256")), d)


class Census(unittest.TestCase):
    def test_require_dict_returns_obj(self):
        o = {"a": 1}
        self.assertIs(E.require_dict(o, ("a",)), o)

    def test_check_exact_names_messages(self):
        errs = E.check_exact_names(["a", "a", "c"], ["a", "b"])
        txt = " ".join(errs)
        self.assertIn("duplicate", txt)
        self.assertIn("missing", txt)
        self.assertIn("extra", txt)

    def test_diff_paths_reports_pointer(self):
        self.assertEqual(E.diff_paths({"a/b": [0, {"c": 1}]}, {"a/b": [0, {"c": True}]}), ["/a~1b/1/c: type int != bool"])
        self.assertEqual(len(E.diff_paths([1, 2, 3], [True, 2], limit=None)), 2)   # length + element 0
        self.assertEqual(len(E.diff_paths(list(range(50)), [str(i) for i in range(50)], limit=3)), 3)


class AtomicIO(unittest.TestCase):
    def test_atomic_dump_and_unlink_stale(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "gate.json")
            self.assertFalse(E.unlink_stale(p))
            digest = E.atomic_dump_json({"verdict": "PASS", "n": 2}, p)
            with open(p, "rb") as f:
                raw = f.read()
            self.assertEqual(digest, hashlib.sha256(raw).hexdigest())
            self.assertEqual(E.loads_strict(raw), {"verdict": "PASS", "n": 2})
            self.assertEqual(sorted(os.listdir(d)), ["gate.json"], "temp file left behind")
            self.assertEqual(os.stat(p).st_mode & 0o777, 0o644)
            # stale PASS + crashed producer: unlink_stale first, so no verdict survives
            self.assertTrue(E.unlink_stale(p))
            self.assertFalse(os.path.exists(p))
            os.mkdir(os.path.join(d, "dir"))
            with self.assertRaises(IsADirectoryError):
                E.unlink_stale(os.path.join(d, "dir"))

    def test_atomic_dump_refuses_nan_and_keeps_old_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "gate.json")
            E.atomic_dump_json({"verdict": "FAIL"}, p)
            for bad in ({"x": float("nan")}, {1: "a", "1": "b"}, {"x": object()}, {"a": "\ud800"}, {"\udfff": 1}):
                with self.assertRaises(E.StrictJSONError):
                    E.atomic_dump_json(bad, p)
            self.assertEqual(E.load_strict(p), {"verdict": "FAIL"})
            self.assertEqual(sorted(os.listdir(d)), ["gate.json"])


class Digests(unittest.TestCase):
    def test_sha256_file_and_tree(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "a", "b"))
            for rel, data in (("x.txt", b"1"), ("a/b/y.bin", b"22")):
                with open(os.path.join(d, *rel.split("/")), "wb") as f:
                    f.write(data)
            self.assertEqual(E.sha256_file(os.path.join(d, "x.txt")), hashlib.sha256(b"1").hexdigest())
            man = E.tree_manifest(d)
            self.assertEqual(list(man), ["a/b/y.bin", "x.txt"])
            t1 = E.sha256_tree(d)
            self.assertTrue(E.is_hex64(t1))
            os.rename(os.path.join(d, "x.txt"), os.path.join(d, "z.txt"))       # a rename changes the digest
            t2 = E.sha256_tree(d)
            self.assertNotEqual(t1, t2)
            with open(os.path.join(d, "z.txt"), "wb") as f:                     # so does one byte
                f.write(b"2")
            self.assertNotEqual(t2, E.sha256_tree(d))
            os.symlink("z.txt", os.path.join(d, "link"))
            with self.assertRaises(E.EvidenceError):
                E.sha256_tree(d)
            self.assertIn("link", E.tree_manifest(d, follow_symlinks=True))
            with self.assertRaises(E.EvidenceError):
                E.sha256_tree(os.path.join(d, "z.txt"))

    def test_receipt_chain_against_disk(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "run"))
            with open(os.path.join(d, "run", "out.json"), "wb") as f:
                f.write(b'{"ok":true}')
            dg = E.sha256_file(os.path.join(d, "run", "out.json"))
            r1 = E.make_receipt("run", {"run/out.json": dg})
            r2 = E.make_receipt("score", {"run/out.json": dg}, prev=r1)
            self.assertEqual(E.verify_receipt_chain([r1, r2], ["run", "score"], root=d), [])
            # a receipt survives a JSON round trip (atomic_dump_json -> load_strict)
            p = os.path.join(d, "r2.json")
            E.atomic_dump_json(r2, p)
            self.assertEqual(E.verify_receipt_chain([r1, E.load_strict(p)], ["run", "score"], root=d), [])
            with open(os.path.join(d, "run", "out.json"), "wb") as f:
                f.write(b'{"ok":false}')
            errs = E.verify_receipt_chain([r1, r2], ["run", "score"], root=d)
            self.assertEqual(len(errs), 2, errs)
            os.unlink(os.path.join(d, "run", "out.json"))
            self.assertTrue(all("unreadable" in e for e in E.verify_receipt_chain([r1, r2], ["run", "score"], root=d)))


class Pass1Regressions(unittest.TestCase):
    """cr-m2-evidence-lib Pass-1 (2026-12-08) Class-A A1-A3 and minors 1-3, reproduced exactly as the critic ran them."""

    def test_a1_every_receipt_canonical_and_nonempty_chain(self):
        r1 = E.make_receipt("build", {"b/o.json": "a" * 64})
        self.assertEqual(E.verify_receipt_chain([r1], ["build"]), [])
        bad = dict(r1, note=float("nan"))
        self.assertTrue(E.verify_receipt_chain([bad], ["build"]))
        r2 = E.make_receipt("score", {"s/g.json": "a" * 64}, prev=r1)
        self.assertEqual(E.verify_receipt_chain([r1, r2], ["build", "score"]), [])
        for v in (float("nan"), float("inf"), "\ud800", {1: "x"}):
            errs = E.verify_receipt_chain([r1, dict(r2, note=v)], ["build", "score"])
            self.assertTrue(any("canonical" in e for e in errs), (v, errs))
        self.assertTrue(E.verify_receipt_chain([], []))
        self.assertTrue(E.verify_receipt_chain([], ["build"]))
        self.assertTrue(E.verify_receipt_chain([r1], []))

    def test_a1_root_symlink_escape(self):
        with tempfile.TemporaryDirectory() as top:
            root, outside = os.path.join(top, "root"), os.path.join(top, "outside")
            os.makedirs(os.path.join(root, "run"))
            os.makedirs(outside)
            secret = os.path.join(outside, "outside_secret.txt")
            with open(secret, "wb") as f:
                f.write(b"secret")
            dg = E.sha256_file(secret)
            os.symlink(secret, os.path.join(root, "run", "out.json"))
            r = E.make_receipt("run", {"run/out.json": dg})
            errs = E.verify_receipt_chain([r], ["run"], root=root)
            self.assertTrue(any("symlink" in e for e in errs), errs)
            # symlinked directory component, and a symlink to a file INSIDE the root, are refused too
            os.symlink(outside, os.path.join(root, "linkdir"))
            r = E.make_receipt("run", {"linkdir/outside_secret.txt": dg})
            self.assertTrue(E.verify_receipt_chain([r], ["run"], root=root))
            with open(os.path.join(root, "real.json"), "wb") as f:
                f.write(b"secret")
            os.symlink("real.json", os.path.join(root, "alias.json"))
            r = E.make_receipt("run", {"alias.json": dg})
            self.assertTrue(E.verify_receipt_chain([r], ["run"], root=root))
            r = E.make_receipt("run", {"real.json": dg})
            self.assertEqual(E.verify_receipt_chain([r], ["run"], root=root), [])
            # the root itself may be reached through a symlink (realpath of root is the boundary)
            os.symlink(root, os.path.join(top, "rootlink"))
            self.assertEqual(E.verify_receipt_chain([r], ["run"], root=os.path.join(top, "rootlink")), [])
            # a directory or fifo where the output should be is not a regular file
            os.mkdir(os.path.join(root, "d.json"))
            os.mkfifo(os.path.join(root, "f.json"))
            for rel in ("d.json", "f.json"):
                errs = E.verify_receipt_chain([E.make_receipt("run", {rel: dg})], ["run"], root=root)
                self.assertTrue(any("regular" in e for e in errs), errs)
            self.assertTrue(E.verify_receipt_chain([r], ["run"], root=os.path.join(top, "missing")))

    def test_a2_host_only_never_hides_ptx_or_fatal(self):
        info = "cuobjdump info : File 'x' does not contain device code\n"
        for out, err in (("PTX file 1: evil.ptx\n", info), ("", "cuobjdump fatal : does not contain device code\n"),
                         ("", info + "cuobjdump fatal : bad ELF\n"), ("garbage\n", info)):
            with self.assertRaises(E.EvidenceError, msg=(out, err)):
                E.parse_cuobjdump_lptx(1, out, err, allow_host_only=True)
        self.assertEqual(E.parse_cuobjdump_lptx(1, "", info, allow_host_only=True), 0)
        self.assertEqual(E.parse_cuobjdump_lptx(1, info, "", allow_host_only=True), 0)

    def test_minor1_error_in_path_is_not_a_diagnostic(self):
        msg = "cuobjdump info : No PTX file found to extract from '/tmp/error/libswg.so'.\n"
        self.assertEqual(E.parse_cuobjdump_lptx(0, "", msg), 0)
        for err in ("cuobjdump error : x\n", "cuobjdump fatal : x\n", "nvdisasm fatal : x\n"):
            with self.assertRaises(E.EvidenceError):
                E.parse_cuobjdump_lptx(0, "", err)

    def test_a3_surrogate_never_emitted(self):
        for obj in ({"a": "\ud800"}, {"\udc00": 1}, ["\udfff"], ("\ud800",)):
            with self.assertRaises(E.StrictJSONError):
                E.dumps_strict(obj)
            with self.assertRaises(E.StrictJSONError):
                E.canonical_json_bytes(obj)
        # everything dumps_strict emits, loads_strict reads back
        ok = {"a": "\u00e9\U0001f30a", "b": [1, 0.5, None, True]}
        self.assertEqual(E.loads_strict(E.dumps_strict(ok)), ok)

    def test_a3_pep604_and_minor2_json_decoder(self):
        for src in ("ok = isinstance(x, int | float)\n", "ok = isinstance(x, int | str)\n",
                    "ok = isinstance(x, float | int | None)\n"):
            self.assertEqual([f[1] for f in E.lint_python_source(src)], ["isinstance-int-bool"], src)
        self.assertEqual(E.lint_python_source("ok = isinstance(x, float | str)\n"), [])
        for src in ("import json.decoder\nd = json.decoder.JSONDecoder().decode(s)\n",
                    "from json.decoder import JSONDecoder\nd = JSONDecoder().decode(s)\n"):
            self.assertEqual([f[1] for f in E.lint_python_source(src)], ["raw-json-load"], src)

    def test_minor3_other_gate_json_is_not_rm_gate_json(self):
        tail = "python3 score.py || true\ngrep PASS gate.json\n"
        self.assertEqual([f[1] for f in E.lint_shell_source("rm -f other_gate.json\n" + tail)], ["stale-gate-json"])
        self.assertEqual([f[1] for f in E.lint_shell_source("rm -f gate.json.old\n" + tail)], ["stale-gate-json"])
        for rm in ("rm -f gate.json\n", 'rm -f "$W/gate.json"\n', "rm -f -- $W/gate.json; ", "rm -f 'gate.json'\n"):
            self.assertEqual(E.lint_shell_source(rm + tail), [], rm)


class PreCritic(unittest.TestCase):
    """scripts/agent/pre_critic.sh positive and negative self-tests on temporary files (no recursion: --no-selftest)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, name, text):
        p = os.path.join(self.d, name)
        with open(p, "w", encoding="utf-8") as f:
            f.write(text)
        return p

    def test_script_syntax(self):
        p = subprocess.run(["bash", "-n", PRE_CRITIC], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.assertEqual(p.returncode, 0, p.stdout)
        self.assertTrue(os.access(PRE_CRITIC, os.X_OK), "pre_critic.sh is not executable")

    def test_clean_files_pass(self):
        a = self.write("score_ok.py", "from tests.lib.swg_evidence import load_strict, is_exact_int\n"
                                      "def ok(p):\n    d = load_strict(p)\n    return is_exact_int(d.get('rc'))\n")
        b = self.write("gate_ok.sh", '#!/usr/bin/env bash\nrm -f -- "$W/gate.json"\n'
                                     'python3 score.py --out "$W/gate.json" || true\ngrep -q PASS "$W/gate.json"\n')
        c = self.write("notes.txt", "free text with json.load( and == True\n")
        rc, out = run_pre_critic(["--files", a, b, c], cwd=self.d)
        self.assertEqual(rc, 0, out)
        self.assertRegex(out, r"(?m)^pre_critic PASS 3/3$")
        self.assertIn("CHECK SKIP", out)

    def test_each_negative_fails_with_file_line_rule(self):
        cases = {
            "raw_json_load.py": ("import json\n\nd = json.load(open('gate.json'))\n", 3, "raw-json-load"),
            "raw_json_loads.py": ("import json\nd = json.loads(s)\n", 2, "raw-json-load"),
            "isinstance_int.py": ("x = 1\nok = isinstance(x, int)\n", 2, "isinstance-int-bool"),
            "isinstance_num.py": ("ok = isinstance(v, (int, float))\n", 1, "isinstance-int-bool"),
            "eq_true.py": ("d = {}\nif d.get('pass') == True:\n    pass\n", 2, "eq-bool-literal"),
            "eq_false.py": ("ok = d['x'] == False\n", 1, "eq-bool-literal"),
            "git_show_main.py": (f"BASE = '{T.GSM}tests/x.py'\n", 1, "git-show-main"),
            "git_show_main.sh": (f"#!/bin/bash\n{T.GSM}tests/x.py > /tmp/x\n", 2, "git-show-main"),
            "stale_gate.sh": ('#!/bin/bash\npython3 score.py || true\ncat "$W/gate.json"\n', 2, "stale-gate-json"),
            "syntax.py": ("def f(:\n    pass\n", 1, "syntax"),
        }
        for name, (src, line, rule) in cases.items():
            p = self.write(name, src)
            rc, out = run_pre_critic(["--files", p], cwd=self.d)
            self.assertEqual(rc, 1, f"{name}: {out}")
            self.assertIn(f"{p}:{line}: {rule}:", out, f"{name}: {out}")
            self.assertRegex(out, r"(?m)^pre_critic FAIL \d+/\d+$", name)

    def test_shell_syntax_error_fails(self):
        p = self.write("broken.sh", "#!/bin/bash\nif then fi\n")
        rc, out = run_pre_critic(["--files", p], cwd=self.d)
        self.assertEqual(rc, 1, out)
        self.assertIn("CHECK FAIL bash-n", out)

    def test_whole_lint_corpus_through_script(self):
        paths, want = [], {}
        for i, c in enumerate(T.LINT_TAMPERS + T.LINT_CONTROLS):
            p = self.write(f"v{i:03d}_{c.name.replace('.', '_')}.{'py' if c.kind == 'python' else 'sh'}", c.source)
            paths.append(p)
            want[p] = c.rule
        rc, out = run_pre_critic(["--files"] + paths, cwd=self.d)
        self.assertEqual(rc, 1, out)
        for p, rule in want.items():
            if rule is None:
                self.assertNotRegex(out, re.escape(p) + r":\d+: ", f"control flagged: {p}")
            elif rule == "bash-n":
                self.assertIn(f"CHECK FAIL bash-n {p}", out)
            else:
                self.assertRegex(out, re.escape(p) + r":\d+: " + re.escape(rule) + ":", f"tamper missed: {p}")
        n_t = len(T.LINT_TAMPERS)
        m = re.search(r"(?m)^pre_critic FAIL (\d+)/(\d+)$", out)
        self.assertIsNotNone(m, out)
        self.assertEqual(int(m.group(2)) - int(m.group(1)), n_t, out)

    def test_missing_file_and_usage_errors(self):
        rc, out = run_pre_critic(["--files", os.path.join(self.d, "nope.py")], cwd=self.d)
        self.assertEqual(rc, 1, out)
        self.assertIn("missing", out)
        rc, out = run_pre_critic(["--bogus"], cwd=self.d)
        self.assertEqual(rc, 2, out)
        rc, out = run_pre_critic(["--files"], cwd=self.d)
        self.assertEqual(rc, 2, out)

    def test_git_mode_changed_files_and_diff_check(self):
        g = ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false",
             "-c", "core.hooksPath=/dev/null"]
        env = _env()

        def git(*a):
            subprocess.run(g + list(a), cwd=self.d, env=env, check=True, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL)
        git("init", "-q", "-b", "main")
        self.write("old.py", "import json\nd = json.load(f)\n")           # legacy debt on main is not linted
        git("add", "-A")
        git("commit", "-q", "-m", "base")
        git("checkout", "-q", "-b", "lane/x")
        self.write("new_ok.py", "from tests.lib.swg_evidence import loads_strict\nd = loads_strict(s)\n")
        git("add", "-A")
        git("commit", "-q", "-m", "ok")
        rc, out = run_pre_critic(["--base", "main"], cwd=self.d)
        self.assertEqual(rc, 0, out)
        self.assertIn("1 changed file(s)", out)
        self.assertNotIn("old.py", out)
        self.assertRegex(out, r"(?m)^pre_critic PASS 2/2$")                # lint + diff-check
        self.write("new_bad.py", "ok = x == True   \n")                   # untracked: lint + whitespace
        rc, out = run_pre_critic(["--base", "main"], cwd=self.d)
        self.assertEqual(rc, 1, out)
        self.assertIn("new_bad.py:1: eq-bool-literal", out)
        self.assertIn("new_bad.py:1: whitespace", out)
        os.unlink(os.path.join(self.d, "new_bad.py"))
        with open(os.path.join(self.d, "new_ok.py"), "a") as f:            # tracked change: git diff --check
            f.write("y = 1 \n")
        rc, out = run_pre_critic(["--base", "main"], cwd=self.d)
        self.assertEqual(rc, 1, out)
        self.assertIn("CHECK FAIL diff-check", out)
        rc, out = run_pre_critic(["--base", "no-such-ref"], cwd=self.d)
        self.assertEqual(rc, 2, out)


if __name__ == "__main__":
    unittest.main()
