"""Unit + tamper / missing-provenance tests of tools/matrix_census.py (lane m5-matrix-census).

    python3 -I -B -m unittest discover -s tests/lib -t . -p test_matrix_census.py

Standard library only; no build, no GPU.  Every tamper case runs on a private temporary root (copies of features.yaml,
src/abi/gate.cpp, the slice predicates, the committed docs and - where the SWAN source itself is tampered - the SWAN
41.51 file set), so the worktree is never touched.
"""
import contextlib
import io
import os
import shutil
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, ROOT)
import matrix_census as mc  # noqa: E402
from tests.lib import swg_evidence as ev  # noqa: E402

SMALL = ["features.yaml", "src/abi/gate.cpp", mc.JSON_OUT, mc.MD_OUT] + mc.PREDICATE_FILES


def run_main(argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        rc = mc.main(argv)
    return rc, out.getvalue()


class TmpRoot:
    """A private census root: small files copied, SWAN 41.51 directory symlinked (copied when copy_swan=True)."""

    def __init__(self, copy_swan=False):
        self.copy_swan = copy_swan

    def __enter__(self):
        self.dir = tempfile.mkdtemp(prefix="m5census.")
        for rel in SMALL:
            dst = os.path.join(self.dir, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copyfile(os.path.join(ROOT, rel), dst)
        src = os.path.join(ROOT, mc.SWAN_DIR)
        dst = os.path.join(self.dir, mc.SWAN_DIR)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if self.copy_swan:
            os.makedirs(dst)
            for f in mc.swan_files(ROOT):
                shutil.copyfile(os.path.join(src, f), os.path.join(dst, f))
        else:
            os.symlink(src, dst)
        return self

    def __exit__(self, *exc):
        shutil.rmtree(self.dir)
        return False

    def path(self, rel):
        return os.path.join(self.dir, rel)

    def edit(self, rel, old, new, count=1):
        p = self.path(rel)
        with open(p, encoding="latin-1") as f:
            s = f.read()
        if old not in s:
            raise AssertionError(f"tamper anchor not found in {rel}: {old[:60]!r}")
        with open(p, "w", encoding="latin-1") as f:
            f.write(s.replace(old, new, count))


@contextlib.contextmanager
def patched(obj, name, value):
    old = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, old)


class Scanner(unittest.TestCase):
    def test_code_of_comments_strings(self):
        self.assertEqual(mc.code_of("C     IWIND = 3", "x.ftn"), "")
        self.assertEqual(mc.code_of("!PUN  IWIND = 3", "x.ftn"), "")
        self.assertEqual(mc.code_of("      ! IWIND = 3", "x.ftn90"), "")
        self.assertEqual(mc.code_of("      IWIND = 3   ! was 2", "x.ftn").strip(), "IWIND = 3")
        self.assertNotIn("IWIND", mc.code_of("      WRITE (*,*) 'IWIND = 3'", "x.ftn"))
        self.assertEqual(mc.code_of("   if (iwind == 8) then", "x.ftn90").strip(), "IF (IWIND == 8) THEN")

    def _vals(self, code, kind="int", var="IWIND", role=None):
        o = {"var": var, "kind": kind}
        s, t = mc.patterns(o, var)
        out = []
        for r, rx, fixed in s + t:
            if role and r != role:
                continue
            for m in rx.finditer(code):
                out.append((r, fixed if fixed is not None else m.group(1)))
        return out

    def test_int_patterns(self):
        self.assertEqual(self._vals("IWIND = 3"), [("set", "3")])
        self.assertEqual(self._vals("IF (IWIND.EQ.4) X = 1"), [("test", "4")])
        self.assertEqual(self._vals("IF (5 .EQ. IWIND) X = 1"), [("test", "5")])
        self.assertEqual(self._vals("IF (IWIND /= 0) X = 1"), [("test", "0")])
        self.assertEqual(self._vals("IF (IWIND == 8) X = 1"), [("test", "8")])
        self.assertEqual(self._vals("IWINDX = 3"), [])
        self.assertEqual(self._vals("A%IWIND = 3"), [])
        self.assertEqual(self._vals("IWIND = 3.5"), [])
        self.assertEqual(self._vals("IF (IWIND.GE.3) X = 1"), [])

    def test_logical_patterns(self):
        self.assertEqual(self._vals("VARFR = .TRUE.", "logical", "VARFR"), [("set", "1")])
        self.assertEqual(self._vals("VARFR = .FALSE.", "logical", "VARFR"), [("set", "0")])
        self.assertEqual(self._vals("IF (.NOT.VARFR) THEN", "logical", "VARFR"), [("test", "0")])
        self.assertEqual(self._vals("IF (VARFR) THEN", "logical", "VARFR"), [("test", "1")])

    def test_unknown_kind_fails_closed(self):
        with self.assertRaises(mc.CensusError):
            mc.patterns({"var": "X", "kind": "real"}, "X")


class RealTree(unittest.TestCase):
    def test_check_passes_on_repo(self):
        rc, out = run_main(["--root", ROOT, "--check"])
        self.assertEqual(rc, 0, out)
        self.assertIn("matrix_census PASS", out)

    def test_deterministic_and_committed(self):
        a, ea = mc.build(ROOT)
        b, eb = mc.build(ROOT)
        self.assertEqual(ea, [])
        self.assertEqual(mc.render_json(a), mc.render_json(b))
        with open(os.path.join(ROOT, mc.JSON_OUT), "rb") as f:
            self.assertEqual(f.read(), mc.render_json(a).encode("utf-8"))
        with open(os.path.join(ROOT, mc.MD_OUT), "rb") as f:
            self.assertEqual(f.read(), mc.render_md(a).encode("utf-8"))

    def test_every_features_row_is_in_census_with_its_status(self):
        c, _ = mc.build(ROOT)
        rows = mc.yaml_rows(ROOT)
        got = {(o["row"], v["row_value"]): v for o in c["options"] for v in o["values"]}
        for rid, val, st, _sl in rows:
            self.assertIn((rid, val), got)
            self.assertEqual(got[(rid, val)]["class"], st)
            self.assertEqual(got[(rid, val)]["basis"], "features.yaml")
        n = sum(1 for o in c["options"] for v in o["values"] if v["basis"] == "features.yaml")
        self.assertEqual(n, len(rows))

    def test_every_value_classified_and_cited(self):
        c, _ = mc.build(ROOT)
        total = 0
        for o in c["options"]:
            for v in o["values"]:
                total += 1
                self.assertIn(v["class"], mc.CLASSES)
                self.assertTrue(v["set"] or v["test"] or v["alias"], (o["row"], v["value"]))
                if v["class"] in (mc.R1, mc.R2):
                    self.assertIn(v["sprint"], mc.SPRINTS)
        self.assertEqual(total, c["total_values"])
        self.assertEqual(sum(c["counts"].values()), total)
        self.assertTrue(ev.is_exact_int(total))

    def test_known_provenance_anchors(self):
        # spot checks read directly from SWAN 41.51 (swanpre1.ftn FRIC handler, swmod1 docs) and v2.4.0 census counts
        c, _ = mc.build(ROOT)
        ibot = {v["value"]: v for o in c["options"] if o["row"] == "friction.ibot" for v in o["values"]}
        self.assertIn("swanpre1.ftn:2565", ibot["2"]["set"])
        self.assertIn("swanpre1.ftn:2569", ibot["3"]["set"])
        self.assertEqual(ibot["2"]["class"], mc.VAL)
        self.assertEqual(ibot["5"]["class"], "gpu-implemented")
        got = {(o["row"], v["value"]): v for o in c["options"] for v in o["values"]}
        for k in (("grid.type", "5"), ("wind.iwind", "3"), ("whitecapping.iwcap", "1")):
            self.assertEqual(got[k]["class"], mc.VAL, k)
            self.assertEqual(got[k]["basis"], "features.yaml", k)
        self.assertEqual(c["counts"], {"host-io": 7, "gpu-validated": 59, "gpu-implemented": 62,
                                       "release-1-gap": 0, "release-2-full": 0})
        self.assertEqual(c["total_values"], 128)


class Tamper(unittest.TestCase):
    def _check(self, root):
        return run_main(["--root", root, "--check"])

    def test_tmp_root_baseline_passes(self):
        with TmpRoot() as t:
            rc, out = self._check(t.dir)
            self.assertEqual(rc, 0, out)

    def test_shifted_cite_line_fails(self):
        with TmpRoot() as t:
            t.edit(mc.JSON_OUT, '"swanpre1.ftn:2565"', '"swanpre1.ftn:2566"')
            rc, out = self._check(t.dir)
            self.assertEqual(rc, 1)
            self.assertIn("does not carry", out)

    def test_nonexistent_cite_fails(self):
        with TmpRoot() as t:
            t.edit(mc.JSON_OUT, '"swanpre1.ftn:2565"', '"swanpre1.ftn:999999"')
            rc, out = self._check(t.dir)
            self.assertEqual(rc, 1)
            self.assertIn("does not exist", out)

    def test_class_flip_in_json_fails(self):
        with TmpRoot() as t:
            t.edit(mc.JSON_OUT, '"class": "gpu-implemented"', '"class": "gpu-validated"')
            rc, out = self._check(t.dir)
            self.assertEqual(rc, 1)
            self.assertIn("differs from the regenerated census", out)

    def test_duplicate_key_json_fails(self):
        with TmpRoot() as t:
            t.edit(mc.JSON_OUT, '"schema": ', '"schema": "x",\n "schema": ')
            rc, out = self._check(t.dir)
            self.assertEqual(rc, 1)
            self.assertIn("not strict JSON", out)

    def test_md_edit_fails(self):
        with TmpRoot() as t:
            t.edit(mc.MD_OUT, "| `release-1-gap` |", "| `release-1-gap` | 0 |")
            rc, out = self._check(t.dir)
            self.assertEqual(rc, 1)
            self.assertIn(mc.MD_OUT, out)

    def test_missing_json_fails(self):
        with TmpRoot() as t:
            os.unlink(t.path(mc.JSON_OUT))
            rc, out = self._check(t.dir)
            self.assertEqual(rc, 1)
            self.assertIn("unreadable", out)

    def test_swan_source_shift_fails(self):
        with TmpRoot(copy_swan=True) as t:
            t.edit(os.path.join(mc.SWAN_DIR, "swanpre1.ftn"), "\n", "\n!\n")
            rc, out = self._check(t.dir)
            self.assertEqual(rc, 1)

    def test_swan_setter_removed_is_missing_provenance(self):
        # IBOT = 5 (FRIC RIP, swanpre1.ftn:2572) is the only setter; drop it -> the value loses its setter cite
        with TmpRoot(copy_swan=True) as t:
            t.edit(os.path.join(mc.SWAN_DIR, "swanpre1.ftn"), "          IBOT = 5", "          IBOT = IBOT")
            c, errs = mc.build(t.dir)
            ibot = {v["value"]: v for o in c["options"] if o["row"] == "friction.ibot" for v in o["values"]}
            self.assertEqual(ibot["5"]["set"], [])
            rc, out = self._check(t.dir)
            self.assertEqual(rc, 1)

    def test_features_row_without_provenance_fails(self):
        with TmpRoot() as t:
            t.edit("features.yaml", "  - {id: wind.iwind, value: \"5\"",
                   "  - {id: wind.iwind, value: \"77\", status: gpu-implemented, slice: x, tests: [V0]}\n"
                   "  - {id: wind.iwind, value: \"5\"")
            _c, errs = mc.build(t.dir)
            self.assertTrue(any("wind.iwind=77 has no SWAN 41.51 provenance" in e for e in errs), errs)
            self.assertTrue(any("kRows != features.yaml" in e for e in errs), errs)

    def test_features_status_extends_without_hardcoding(self):
        # removing a features.yaml + gate.cpp row (IBOT=5) falls back to POLICY (release-2-full) dynamically
        c0, e0 = mc.build(ROOT)
        self.assertEqual(e0, [])
        n0 = c0["features_yaml_rows"]
        with TmpRoot() as t:
            t.edit("features.yaml",
                   '  - {id: friction.ibot, value: "5", status: gpu-implemented, slice: stage2-s2-structured, tests: [V0S, V2S, V3S]}\n',
                   "")
            t.edit("src/abi/gate.cpp", '    {"friction.ibot", "5", FeatureStatus::GpuImplemented},\n', "")
            c, errs = mc.build(t.dir)
            self.assertEqual(errs, [])
            ibot = {v["value"]: v for o in c["options"] if o["row"] == "friction.ibot" for v in o["values"]}
            self.assertEqual(ibot["5"]["class"], mc.R2)
            self.assertEqual(c["features_yaml_rows"], n0 - 1)

    def test_render_md_promoted_count_is_dynamic(self):
        # promoting a further features.yaml row (IBOT=4 gpu-implemented -> gpu-validated in BOTH files) updates by-basis and md
        c0, e0 = mc.build(ROOT)
        self.assertEqual(e0, [])
        p0 = c0["gpu_validated_by_basis"]["features.yaml"]
        with TmpRoot() as t:
            t.edit("features.yaml",
                   '  - {id: friction.ibot, value: "4", status: gpu-implemented, slice: stage2-s2-structured, tests: [V0S, V2S, V3S]}',
                   '  - {id: friction.ibot, value: "4", status: gpu-validated, slice: stage2-s2-structured, tests: [V0S, V2S, V3S]}')
            t.edit("src/abi/gate.cpp",
                   '    {"friction.ibot", "4", FeatureStatus::GpuImplemented},',
                   '    {"friction.ibot", "4", FeatureStatus::GpuValidated},')
            c, errs = mc.build(t.dir)
            self.assertEqual(errs, [])
        for cc in (c0, c):
            self.assertEqual(sum(cc["gpu_validated_by_basis"].values()), cc["counts"]["gpu-validated"])
            self.assertTrue(ev.is_exact_int(cc["gpu_validated_by_basis"]["features.yaml"]))
        self.assertEqual(c["gpu_validated_by_basis"]["features.yaml"], p0 + 1)
        md0, md = mc.render_md(c0), mc.render_md(c)
        self.assertIn(f"| `features.yaml` | {p0} |", md0)
        self.assertIn(f"| `features.yaml` | {p0 + 1} |", md)
        self.assertIn(f"`features.yaml` ({p0 + 1} promoted rows)", md)
        self.assertNotIn(f"({p0} promoted rows)", md)

    def test_refused_values_never_validated_or_host_io(self):
        # unpromoted Stage-2 rows (IREFR=0, ITFRE=0) stay gpu-implemented (never validated or host-io); ICOND 0..3 stay host-io
        c, _ = mc.build(ROOT)
        got = {(o["row"], v["value"]): v for o in c["options"] for v in o["values"]}
        for k in (("propagation.irefr", "0"), ("propagation.itfre", "0")):
            self.assertIn(k, got)
            self.assertEqual(got[k]["class"], "gpu-implemented", k)
            self.assertNotIn(got[k]["class"], (mc.VAL, mc.HIO), k)
        self.assertEqual(got[("init.icond", "4")]["class"], mc.VAL)
        for v in ("0", "1", "2", "3"):
            self.assertEqual(got[("init.icond", v)]["class"], mc.HIO)

    def test_gate_off_basis_must_be_proven(self):
        with TmpRoot() as t:
            t.edit("src/abi/gate.cpp", '  if (I("ICUR", 0) != 0) row("current.icur", num(I("ICUR", 0)));\n', "")
            _c, errs = mc.build(t.dir)
            self.assertTrue(any("current.icur=0: basis gate-off not proven" in e for e in errs), errs)

    def test_slice_basis_must_be_proven(self):
        with TmpRoot() as t:
            # drop wind.idrag=1 from features.yaml + gate.cpp so POLICY's basis='slice' path is exercised
            t.edit("features.yaml",
                   '  - {id: wind.idrag, value: "1", status: gpu-validated, slice: m1b-m1pos-integrate, tests: [V0M, V2M, V3M]}\n',
                   "")
            t.edit("src/abi/gate.cpp", '    {"wind.idrag", "1", FeatureStatus::GpuValidated},\n', "")
            for p in mc.PREDICATE_FILES:
                with open(t.path(p), "w", encoding="utf-8") as f:
                    f.write("// empty\n")
            _c, errs = mc.build(t.dir)
            self.assertTrue(any("basis slice but IDRAG appears in no slice predicate" in e for e in errs), errs)

    def test_unclassified_value_fails_closed(self):
        pol = dict(mc.POLICY)
        pol["wind.iwind"] = {k: v for k, v in pol["wind.iwind"].items() if k != "8"}
        with TmpRoot() as t:
            t.edit("features.yaml",
                   '  - {id: wind.iwind, value: "8", status: gpu-implemented, slice: stage2-s2-structured, tests: [V0S, V2S, V3S]}\n',
                   "")
            t.edit("src/abi/gate.cpp", '    {"wind.iwind", "8", FeatureStatus::GpuImplemented},\n', "")
            with patched(mc, "POLICY", pol):
                _c, errs = mc.build(t.dir)
        self.assertTrue(any("wind.iwind=8: unclassified" in e for e in errs), errs)

    def test_stale_policy_fails_closed(self):
        pol = dict(mc.POLICY)
        pol["wind.iwind"] = dict(pol["wind.iwind"], **{"99": (mc.R2, "SP-C", "ghost")})
        with patched(mc, "POLICY", pol):
            _c, errs = mc.build(ROOT)
        self.assertTrue(any("wind.iwind=99: policy entry without SWAN 41.51 provenance" in e for e in errs), errs)

    def test_unknown_sprint_and_class_fail(self):
        pol = dict(mc.POLICY)
        pol["grid.oned"] = {"1": (mc.R2, "SP-Z", "x")}
        pol["grid.repeating_x"] = {"1": ("maybe", "SP-H", "x")}
        with TmpRoot() as t:
            t.edit("features.yaml",
                   '  - {id: grid.oned, value: "1", status: gpu-implemented, slice: stage2-s2-structured, tests: [V0S, V2S, V3S]}\n',
                   "")
            t.edit("features.yaml",
                   '  - {id: grid.repeating_x, value: "1", status: gpu-implemented, slice: stage2-s2-structured, tests: [V0S, V2S, V3S]}\n',
                   "")
            t.edit("src/abi/gate.cpp", '    {"grid.oned", "1", FeatureStatus::GpuImplemented},\n', "")
            t.edit("src/abi/gate.cpp", '    {"grid.repeating_x", "1", FeatureStatus::GpuImplemented},\n', "")
            with patched(mc, "POLICY", pol):
                _c, errs = mc.build(t.dir)
        self.assertTrue(any("unknown sprint 'SP-Z'" in e for e in errs), errs)
        self.assertTrue(any("unknown class 'maybe'" in e for e in errs), errs)

    def test_registry_option_without_source_fails(self):
        reg = list(mc.REGISTRY) + [{"row": "ghost.opt", "var": "GHOSTVARX", "group": "x", "kind": "int"}]
        with patched(mc, "REGISTRY", reg):
            _c, errs = mc.build(ROOT)
        self.assertTrue(any("ghost.opt: no SWAN 41.51 occurrence" in e for e in errs), errs)

    def test_gate_row_unknown_to_registry_fails(self):
        reg = [o for o in mc.REGISTRY if o["row"] != "qcm.iqcm"]
        with patched(mc, "REGISTRY", reg):
            _c, errs = mc.build(ROOT)
        self.assertTrue(any("gate.cpp emits row 'qcm.iqcm'" in e for e in errs), errs)

    def test_write_refuses_on_errors(self):
        with TmpRoot() as t:
            os.unlink(t.path("features.yaml"))
            rc, out = run_main(["--root", t.dir, "--write"])
            self.assertEqual(rc, 1)
            self.assertIn("FAIL", out)


if __name__ == "__main__":
    unittest.main()
