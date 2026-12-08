"""Committed tamper corpus of SWAN_GPU evidence scorers (lane m2-evidence-lib, Fable Review #3 §4.1-4.3, debt D-EVLIB).

Every Class-A Python scorer trap a critic found between L0148 and L0262 (FINDINGS E23, E31; INBOX cr-b5-block;
MAILBOX FAIL verdicts) is one named vector here, so a lane can replay the whole corpus against the shared helpers of
tests/lib/swg_evidence.py - or against its own scorer functions - before asking for a critic:

    from tests.lib import swg_evidence as E, tamper_corpus as T
    rep = T.replay(E)                                   # the shared library
    rep = T.replay(E, impl={"loads_strict": my_scorer.loads_strict}, helpers={"loads_strict"})   # a lane's own reader
    assert rep["survivors"] == [] and rep["controls_failed"] == []

Ratchet (Review #3 §4.3): a critic's new successful tamper is added here in the same pass, with its ledger source.

A vector is (name, helper, args, kwargs, source) for TAMPERS (the helper must REJECT it) and
(name, helper, args, kwargs, expected, source) for CONTROLS (the helper must ACCEPT it, returning `expected` when that is
not ANY).  `args` may be a callable f(E) -> (args, kwargs) when the input needs the library (receipt chains).
What "reject" means is fixed per helper in REJECT_MODE:
    raises  -> raises ValueError (EvidenceError / StrictJSONError / StrictKVError) or TypeError; any other exception is
               a crash, reported as a survivor;
    false   -> returns exactly False;
    errors  -> returns a non-empty list.
LINT_TAMPERS / LINT_CONTROLS are source snippets for the anti-pattern lint of scripts/agent/pre_critic.sh.
"""
import collections

ANY = object()

Tamper = collections.namedtuple("Tamper", "name helper args kwargs source")
Control = collections.namedtuple("Control", "name helper args kwargs expected source")
LintCase = collections.namedtuple("LintCase", "name kind source rule origin")

REJECT_MODE = {
    "loads_strict": "raises", "loads_jsonl_strict": "raises", "dumps_strict": "raises", "canonical_json_bytes": "raises",
    "parse_kv_strict": "raises", "require_dict": "raises", "parse_ctest_summary": "raises",
    "parse_cuobjdump_lptx": "raises", "parse_cpu_list": "raises", "sha256_bytes": "raises",
    "is_exact_int": "false", "is_exact_num": "false", "is_exact_bool": "false", "is_hex64": "false",
    "is_real_digest": "false", "is_nonempty_str": "false", "exact_equal": "false", "run_json_ok": "false",
    "rc_ok": "false", "mutant_killed": "false",
    "diff_paths": "errors", "check_exact_names": "errors", "check_unique_strings": "errors",
    "verify_receipt_chain": "errors", "run_json_errors": "errors",
}

H64 = "a" * 64
EMPTY = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
NAN, INF = float("nan"), float("inf")


def _t(name, helper, *args, src, **kw):
    return Tamper(name, helper, args, kw, src)


def _c(name, helper, *args, expected=ANY, src, **kw):
    return Control(name, helper, args, kw, expected, src)


# --------------------------------------------------------------------------------------------- receipt chain builders
def _chain(E, steps=("build", "run", "score"), outs=None):
    rs, prev = [], None
    for s in steps:
        r = E.make_receipt(s, outs if outs is not None else {f"{s}/out.json": H64}, prev=prev, commit="c0ffee")
        rs.append(r)
        prev = r
    return rs


def _rx(mutate, expected=("build", "run", "score"), **kw):
    """args builder: a valid chain, mutated in place by `mutate(E, receipts)`."""
    def build(E):
        rs = _chain(E)
        rs = mutate(E, rs) or rs
        return (rs, list(expected)), kw
    return build


def _edit_after_chain(E, rs):
    rs[0]["outputs_sha256"] = {"build/out.json": "b" * 64}     # edited after the next receipt bound it


def _relink(E, rs):
    rs[0]["outputs_sha256"] = {"build/out.json": "b" * 64}
    rs[1]["prev_sha256"] = E.receipt_digest(rs[0])             # re-linked, but rs[2] still points at the old rs[1]


def _set(i, key, val):
    def m(E, rs):
        rs[i][key] = val
    return m


# =============================================================================================== TAMPERS (must reject)
TAMPERS = (
    # ---- strict JSON (E23 a, dead end L0153 "post-parse finite walk", cr-b5-block trap 4)
    _t("json.dup_key_top", "loads_strict", '{"verdict":"FAIL","verdict":"PASS"}', src="L0153 E23a"),
    _t("json.dup_key_nested", "loads_strict", '{"tol":{"rel":5e-6,"rel":0.5}}', src="L0153 strictjson.py doc"),
    _t("json.dup_key_in_list", "loads_strict", '[{"case":"a","case":"b"}]', src="L0153 E23a any depth"),
    _t("json.dup_key_deep", "loads_strict", '{"a":[{"b":{"c":0,"c":1}}]}', src="L0153 E23a any depth"),
    _t("json.dup_shadows_overflow", "loads_strict", '{"seconds":1e309,"seconds":1.2}', src="L0153 dead end"),
    _t("json.overflow_1e309", "loads_strict", '{"rel":1e309}', src="L0148 E23a parse_float"),
    _t("json.overflow_neg", "loads_strict", '{"rel":-1e309}', src="L0148 E23a"),
    _t("json.overflow_in_list", "loads_strict", '[1.0, 2e400]', src="L0148 E23a"),
    _t("json.nan_token", "loads_strict", '{"hs":NaN}', src="L0148 E23a parse_constant"),
    _t("json.inf_token", "loads_strict", '{"ratio":Infinity}', src="L0148 E23a"),
    _t("json.neginf_token", "loads_strict", '{"ratio":-Infinity}', src="L0148 E23a"),
    _t("json.nul_byte_bytes", "loads_strict", b'{"a":1}\x00', src="lane contract NUL"),
    _t("json.nul_byte_str", "loads_strict", '{"a":1}\x00', src="lane contract NUL"),
    _t("json.invalid_utf8", "loads_strict", b'{"exe":"\xff\xfe"}', src="lane contract UTF-8"),
    _t("json.lone_surrogate", "loads_strict", '{"a":"\\ud800"}', src="m2-evidence-lib (unencodable str)"),
    _t("json.bom", "loads_strict", b'\xef\xbb\xbf{"a":1}', src="m2-evidence-lib"),
    _t("json.trailing_garbage", "loads_strict", '{"verdict":"PASS"} junk', src="m2-evidence-lib"),
    _t("json.two_documents", "loads_strict", '{"verdict":"FAIL"}{"verdict":"PASS"}', src="m2-evidence-lib"),
    _t("json.empty", "loads_strict", "", src="L0217 empty evidence"),
    _t("json.whitespace_only", "loads_strict", " \n", src="L0217 empty evidence"),
    _t("json.trailing_comma", "loads_strict", '{"a":1,}', src="m2-evidence-lib"),
    _t("json.single_quotes", "loads_strict", "{'a':1}", src="m2-evidence-lib"),
    _t("json.none_input", "loads_strict", None, src="m2-evidence-lib type"),
    _t("json.int_digit_bomb", "loads_strict", "1" * 5000, src="m2-evidence-lib (int str limit)"),
    _t("json.nesting_bomb", "loads_strict", "[" * 200000 + "]" * 200000, src="m2-evidence-lib (RecursionError)"),
    _t("jsonl.blank_line_mid", "loads_jsonl_strict", '{"a":1}\n\n{"a":2}\n', src="E23a JSONL"),
    _t("jsonl.dup_key_record", "loads_jsonl_strict", '{"a":1}\n{"k":1,"k":2}\n', src="E23a JSONL"),
    _t("jsonl.nan_record", "loads_jsonl_strict", '{"a":NaN}\n', src="E23a JSONL"),
    _t("dumps.nan_value", "dumps_strict", {"x": NAN}, src="E23 allow_nan=False"),
    _t("dumps.inf_value", "dumps_strict", {"x": [INF]}, src="E23 allow_nan=False"),
    _t("dumps.int_key_collision", "dumps_strict", {1: "a", "1": "b"}, src="m2-evidence-lib (json.dumps key coercion)"),
    _t("dumps.bool_key", "dumps_strict", {True: 1}, src="m2-evidence-lib"),
    _t("canon.nan", "canonical_json_bytes", {"x": NAN}, src="E31d receipt hashing"),
    _t("dumps.lone_surrogate_value", "dumps_strict", {"a": "\ud800"}, src="cr-m2-evidence-lib P1 A3"),
    _t("dumps.lone_surrogate_key", "dumps_strict", {"\udfff": 1}, src="cr-m2-evidence-lib P1 A3"),
    _t("dumps.lone_surrogate_in_tuple", "dumps_strict", {"a": ("ok", "\udc80")}, src="cr-m2-evidence-lib P1 A3"),
    _t("canon.lone_surrogate", "canonical_json_bytes", {"a": "\ud800"}, src="cr-m2-evidence-lib P1 A3"),
    # ---- strict key: value (L0220 A3 `_kv` empty keys / NUL bytes; oracle_pin.txt)
    _t("kv.dup_key", "parse_kv_strict", "exe_sha256: a\nexe_sha256: b\n", src="L0220 A3"),
    _t("kv.empty_key", "parse_kv_strict", ": bbd80445\n", src="L0220 A3"),
    _t("kv.missing_colon", "parse_kv_strict", "exe_sha256 bbd80445\n", src="L0220 A3"),
    _t("kv.nul_byte", "parse_kv_strict", b"exe_sha256: a\x00b\n", src="L0220 A3"),
    _t("kv.escape_byte", "parse_kv_strict", "flags: -O\x1b[31m\n", src="L0220 A3 control bytes"),
    _t("kv.crlf", "parse_kv_strict", "flags: -O\r\n", src="m2-evidence-lib (CR hides in value)"),
    _t("kv.tab", "parse_kv_strict", "flags:\t-O\n", src="m2-evidence-lib control bytes"),
    _t("kv.bad_utf8", "parse_kv_strict", b"compiler: gcc \xff\n", src="lane contract"),
    _t("kv.leading_space", "parse_kv_strict", " flags: -O\n", src="m2-evidence-lib"),
    _t("kv.space_in_key", "parse_kv_strict", "exe sha256: a\n", src="m2-evidence-lib"),
    _t("kv.bom", "parse_kv_strict", "﻿flags: -O\n", src="m2-evidence-lib"),
    _t("kv.none", "parse_kv_strict", None, src="m2-evidence-lib type"),
    # ---- type-exact predicates (E31 c: False == 0, True == 1; L0244 bool-as-int; L0262 A2 bool/float band diffs)
    _t("int.true", "is_exact_int", True, src="E31c"),
    _t("int.false", "is_exact_int", False, src="E31c L0244 exit_code:false"),
    _t("int.float", "is_exact_int", 1.0, src="L0262 A2 int-vs-float"),
    _t("int.str", "is_exact_int", "0", src="m2-evidence-lib"),
    _t("int.none", "is_exact_int", None, src="m2-evidence-lib"),
    _t("num.true", "is_exact_num", True, src="E31c"),
    _t("num.nan", "is_exact_num", NAN, src="E23a"),
    _t("num.inf", "is_exact_num", INF, src="E23a"),
    _t("num.neg_inf", "is_exact_num", -INF, src="E23a"),
    _t("num.str", "is_exact_num", "1.5", src="m2-evidence-lib"),
    _t("num.none", "is_exact_num", None, src="m2-evidence-lib"),
    _t("bool.zero", "is_exact_bool", 0, src="E31c"),
    _t("bool.one", "is_exact_bool", 1, src="E31c"),
    _t("bool.str_true", "is_exact_bool", "true", src="m2-evidence-lib"),
    _t("bool.none", "is_exact_bool", None, src="m2-evidence-lib"),
    _t("hex64.upper", "is_hex64", "A" * 64, src="L0262 A1 64-hex"),
    _t("hex64.short", "is_hex64", "a" * 63, src="L0262 A1"),
    _t("hex64.long", "is_hex64", "a" * 65, src="L0262 A1"),
    _t("hex64.newline", "is_hex64", "a" * 64 + "\n", src="m2-evidence-lib (re.match $ trap)"),
    _t("hex64.bytes", "is_hex64", b"a" * 64, src="m2-evidence-lib"),
    _t("hex64.none", "is_hex64", None, src="L0262 A1"),
    _t("digest.zero", "is_real_digest", "0" * 64, src="L0244 zero/empty-digest receipts"),
    _t("digest.empty_file", "is_real_digest", EMPTY, src="L0244 zero/empty-digest receipts"),
    _t("str.blank", "is_nonempty_str", "  ", src="L0244 A3 empty docs"),
    _t("str.empty", "is_nonempty_str", "", src="L0244 A3"),
    _t("str.bytes", "is_nonempty_str", b"x", src="m2-evidence-lib"),
    _t("str.none", "is_nonempty_str", None, src="m2-evidence-lib"),
    # ---- type-exact structural equality (L0262 A2 type-exact band/cache diff; v4_receipt._diff_paths)
    _t("eq.true_vs_1", "exact_equal", True, 1, src="L0262 A2"),
    _t("eq.false_vs_0", "exact_equal", False, 0, src="L0262 A2"),
    _t("eq.int_vs_float", "exact_equal", 1, 1.0, src="L0262 A2"),
    _t("eq.neg_zero", "exact_equal", 0.0, -0.0, src="L0262 A2 repr"),
    _t("eq.nan_nan", "exact_equal", NAN, NAN, src="m2-evidence-lib (repr(nan) == repr(nan))"),
    _t("eq.inf_inf", "exact_equal", INF, INF, src="m2-evidence-lib"),
    _t("eq.list_len", "exact_equal", [1, 2], [1, 2, 3], src="L0262 A2"),
    _t("eq.extra_key", "exact_equal", {"a": 1}, {"a": 1, "b": 2}, src="L0262 A2"),
    _t("eq.nested_bool", "exact_equal", {"a": [True]}, {"a": [1]}, src="L0262 A2 recurse lists"),
    _t("eq.nested_dict_bool", "exact_equal", {"a": {"b": 0}}, {"a": {"b": False}}, src="L0262 A2 recurse dicts"),
    _t("eq.tuple_vs_list", "exact_equal", (1,), [1], src="m2-evidence-lib"),
    _t("eq.str_vs_int", "exact_equal", "1", 1, src="m2-evidence-lib"),
    _t("eq.none_vs_false", "exact_equal", None, False, src="m2-evidence-lib"),
    _t("eq.set", "exact_equal", {1}, {1}, src="m2-evidence-lib (non-JSON type)"),
    _t("diff.bool_in_list", "diff_paths", [0, 1], [False, True], src="L0262 A2"),
    _t("diff.len_mismatch", "diff_paths", [1, 2, 3], [1, 2], src="L0262 A2"),
    # ---- non-object documents and key census (L0244 A2 `isinstance(..., dict)` guard; L0217-L0244 census)
    _t("dict.list", "require_dict", [1], ("verdict",), src="L0244 A2 non-dict JSON"),
    _t("dict.null", "require_dict", None, ("verdict",), src="L0244 A2"),
    _t("dict.str_pass", "require_dict", "PASS", ("verdict",), src="L0244 A2"),
    _t("dict.int", "require_dict", 1, (), src="L0244 A2"),
    _t("dict.bool", "require_dict", True, (), src="L0244 A2"),
    _t("dict.missing_key", "require_dict", {"verdict": "PASS"}, ("verdict", "commit"), src="L0244 census"),
    _t("dict.extra_key", "require_dict", {"verdict": "PASS", "x": 1}, ("verdict",), src="L0244 census exact"),
    _t("dict.keys_as_str", "require_dict", {"v": 1}, "v", src="m2-evidence-lib (str iterated as chars)"),
    _t("names.duplicate", "check_exact_names", ["a", "a", "b"], ["a", "b"], src="L0217-L0244 census duplicate"),
    _t("names.missing", "check_exact_names", ["a"], ["a", "b"], src="census missing row"),
    _t("names.extra", "check_exact_names", ["a", "b", "c"], ["a", "b"], src="census extra row"),
    _t("names.non_string", "check_exact_names", [1, "b"], ["1", "b"], src="census non-string"),
    _t("names.bool", "check_exact_names", ["a", True], ["a"], src="census non-string"),
    _t("names.empty_name", "check_exact_names", ["a", ""], ["a"], src="census empty name"),
    _t("names.str_as_seq", "check_exact_names", "ab", ["a", "b"], src="m2-evidence-lib (str iterated as chars)"),
    _t("names.none", "check_exact_names", None, ["a"], src="m2-evidence-lib"),
    _t("names.expected_dup", "check_exact_names", ["a"], ["a", "a"], src="m2-evidence-lib (bad spec)"),
    _t("unique.str", "check_unique_strings", "abc", src="m2-evidence-lib"),
    _t("unique.dup", "check_unique_strings", ["a", "a"], src="census duplicate"),
    _t("unique.non_str", "check_unique_strings", ["a", 1], src="census non-string"),
    _t("unique.missing_required", "check_unique_strings", ["a"], required=["a", "b"], src="census missing"),
    # ---- run.json (L0244 `exit_code: false`; v4_receipt r1 Neon minor #3)
    _t("run.exit_false", "run_json_ok", {"exit_code": False, "norm_end": True}, src="L0244 exit_code:false"),
    _t("run.exit_float", "run_json_ok", {"exit_code": 0.0, "norm_end": True}, src="L0244"),
    _t("run.exit_str", "run_json_ok", {"exit_code": "0", "norm_end": True}, src="L0244"),
    _t("run.exit_missing", "run_json_ok", {"norm_end": True}, src="L0244"),
    _t("run.exit_none", "run_json_ok", {"exit_code": None, "norm_end": True}, src="L0244"),
    _t("run.exit_1", "run_json_ok", {"exit_code": 1, "norm_end": True}, src="L0244"),
    _t("run.norm_end_1", "run_json_ok", {"exit_code": 0, "norm_end": 1}, src="L0244 truthiness"),
    _t("run.norm_end_str", "run_json_ok", {"exit_code": 0, "norm_end": "true"}, src="L0244 truthiness"),
    _t("run.norm_end_missing", "run_json_ok", {"exit_code": 0}, src="L0244"),
    _t("run.severe_false", "run_json_ok", {"exit_code": 0, "norm_end": True, "severe": False}, src="L0244"),
    _t("run.severe_str", "run_json_ok", {"exit_code": 0, "norm_end": True, "severe": "0"}, src="L0244"),
    _t("run.severe_1", "run_json_ok", {"exit_code": 0, "norm_end": True, "severe": 1}, src="L0244"),
    _t("run.status_failed", "run_json_ok", {"exit_code": 0, "norm_end": True, "status": "failed"}, src="v4_receipt"),
    _t("run.status_upper", "run_json_ok", {"exit_code": 0, "norm_end": True, "status": "OK"}, src="m2-evidence-lib"),
    _t("run.list", "run_json_ok", [{"exit_code": 0, "norm_end": True}], src="L0244 A2 non-dict"),
    _t("run.null", "run_json_ok", None, src="L0244 A2 non-dict"),
    _t("run.str", "run_json_ok", "PASS", src="L0244 A2 non-dict"),
    _t("run.errors_exit_false", "run_json_errors", {"exit_code": False, "norm_end": True}, src="L0244"),
    # ---- rc binding and mutant kills (E23 b/c)
    _t("rc.none", "rc_ok", None, src="E23b unbound rc"),
    _t("rc.false", "rc_ok", False, src="E23b/E31c"),
    _t("rc.str", "rc_ok", "0", src="E23b"),
    _t("rc.float", "rc_ok", 0.0, src="E23b"),
    _t("rc.124", "rc_ok", 124, src="E23b timeout"),
    _t("mutant.rc2", "mutant_killed", 2, 10, 1, src="E23c rc 2 is no kill"),
    _t("mutant.rc124", "mutant_killed", 124, 10, 1, src="E23c timeout is no kill"),
    _t("mutant.rc139", "mutant_killed", 139, 10, 1, src="E23c segfault is no kill"),
    _t("mutant.rc_none", "mutant_killed", None, 10, 1, src="E23c"),
    _t("mutant.rc_false", "mutant_killed", False, 10, 1, src="E23c/E31c"),
    _t("mutant.not_compared", "mutant_killed", 0, 0, 0, src="E23c compared > 0"),
    _t("mutant.no_mismatch", "mutant_killed", 0, 10, 0, src="E23c mismatches > 0"),
    _t("mutant.bool_counts", "mutant_killed", 0, True, True, src="E31c"),
    _t("mutant.more_mismatch_than_compared", "mutant_killed", 0, 3, 4, src="m2-evidence-lib"),
    # ---- CTest summary (L0244 ctest_summary; m2-p0-integrity `26/27`)
    _t("ctest.one_failed", "parse_ctest_summary", "95% tests passed, 1 tests failed out of 20\n", src="L0244"),
    _t("ctest.pct_99", "parse_ctest_summary", "99% tests passed, 0 tests failed out of 20\n", src="L0244"),
    _t("ctest.too_few_expected", "parse_ctest_summary", "100% tests passed out of 19\n", expected_total=20, src="L0244"),
    _t("ctest.too_few_min", "parse_ctest_summary", "100% tests passed out of 19\n", required_min=20, src="L0244"),
    _t("ctest.trailing_digit", "parse_ctest_summary", "100% tests passed out of 200\n", expected_total=20, src="L0244"),
    _t("ctest.missing", "parse_ctest_summary", "Test project /x\nTotal Test time (real) = 1.0 sec\n", src="L0244"),
    _t("ctest.empty", "parse_ctest_summary", "", src="L0244"),
    _t("ctest.unanchored", "parse_ctest_summary", "junk 100% tests passed out of 20\n", src="L0244"),
    _t("ctest.two_summaries", "parse_ctest_summary",
       "100% tests passed out of 20\n100% tests passed out of 20\n", src="L0244"),
    _t("ctest.echoed_summary", "parse_ctest_summary",
       "echo 100% tests passed out of 20\n100% tests passed out of 20\n", src="m2-evidence-lib (2nd unanchored copy)"),
    _t("ctest.failed_marker", "parse_ctest_summary",
       "100% tests passed, 0 tests failed out of 20\nThe following tests FAILED:\n  1 - bad (Failed)\n", src="L0244"),
    _t("ctest.skipped", "parse_ctest_summary",
       "100% tests passed, 0 tests failed out of 2\nThe following tests did not run:\n  2 - gpu (Skipped)\n",
       src="m2-evidence-lib (skipped counted as passed)"),
    _t("ctest.not_run_line", "parse_ctest_summary",
       "1/2 Test #1: a ....   Passed    0.01 sec\n2/2 Test #2: b ....***Not Run   0.00 sec\n"
       "100% tests passed, 0 tests failed out of 2\n", src="m2-evidence-lib"),
    _t("ctest.failed_line", "parse_ctest_summary",
       "1/2 Test #1: a ....   Passed    0.01 sec\n2/2 Test #2: b ....   Exit code 0xc   0.01 sec\n"
       "100% tests passed, 0 tests failed out of 2\n", src="m2-evidence-lib"),
    _t("ctest.denominator", "parse_ctest_summary",
       "1/27 Test #1: a ....   Passed    0.01 sec\n100% tests passed out of 26\n", src="m2-p0-integrity 26/27"),
    _t("ctest.zero_tests", "parse_ctest_summary", "100% tests passed out of 0\n", src="m2-evidence-lib"),
    _t("ctest.no_tests_found", "parse_ctest_summary", "No tests were found!!!\n100% tests passed out of 1\n",
       src="m2-evidence-lib"),
    _t("ctest.missing_lines", "parse_ctest_summary",
       "1/2 Test #1: a ....   Passed    0.01 sec\n100% tests passed out of 2\n", require_test_lines=True,
       src="m2-evidence-lib"),
    _t("ctest.bool_min", "parse_ctest_summary", "100% tests passed out of 20\n", required_min=True, src="E31c"),
    _t("ctest.none_text", "parse_ctest_summary", None, src="m2-evidence-lib"),
    # ---- cuobjdump -lptx (L0244 / L0246 "No PTX file" -> PTX=1; rc ignored)
    _t("ptx.rc1", "parse_cuobjdump_lptx", 1, "", "cuobjdump fatal : Could not open input file\n", src="L0244 rc"),
    _t("ptx.rc255_host_only_not_allowed", "parse_cuobjdump_lptx", 255, "",
       "cuobjdump info    : File 'swangpu' does not contain device code\n", src="L0244 rc"),
    _t("ptx.rc255_other_with_allow", "parse_cuobjdump_lptx", 255, "", "cuobjdump fatal : bad ELF\n",
       allow_host_only=True, src="L0244 rc"),
    _t("ptx.rc_bool", "parse_cuobjdump_lptx", False, "", "", src="E31c"),
    _t("ptx.rc_none", "parse_cuobjdump_lptx", None, "", "", src="E23b"),
    _t("ptx.stderr_fatal_rc0", "parse_cuobjdump_lptx", 0, "", "cuobjdump fatal : something\n", src="m2-evidence-lib"),
    _t("ptx.dup_index", "parse_cuobjdump_lptx", 0, "PTX file    1: a.ptx\nPTX file    1: b.ptx\n", "",
       src="m2-evidence-lib"),
    _t("ptx.gap_index", "parse_cuobjdump_lptx", 0, "PTX file    2: a.ptx\n", "", src="m2-evidence-lib"),
    _t("ptx.malformed", "parse_cuobjdump_lptx", 0, "PTX file: a.ptx\n", "", src="m2-evidence-lib"),
    _t("ptx.unknown_line", "parse_cuobjdump_lptx", 0, "Segmentation fault\n", "", src="m2-evidence-lib"),
    _t("ptx.none_stdout", "parse_cuobjdump_lptx", 0, None, "", src="m2-evidence-lib"),
    _t("ptx.host_only_with_ptx_stdout", "parse_cuobjdump_lptx", 1, "PTX file    1: evil.ptx\n",
       "cuobjdump info    : File 'x' does not contain device code\n", allow_host_only=True, src="cr-m2-evidence-lib P1 A2"),
    _t("ptx.host_only_fatal", "parse_cuobjdump_lptx", 1, "", "cuobjdump fatal : does not contain device code\n",
       allow_host_only=True, src="cr-m2-evidence-lib P1 A2"),
    _t("ptx.host_only_plus_fatal_line", "parse_cuobjdump_lptx", 1, "",
       "cuobjdump info    : File 'x' does not contain device code\ncuobjdump fatal : Could not open input file\n",
       allow_host_only=True, src="cr-m2-evidence-lib P1 A2"),
    _t("ptx.host_only_plus_error_tag", "parse_cuobjdump_lptx", 1, "",
       "cuobjdump info    : File 'x' does not contain device code\nnvdisasm error : bad section\n",
       allow_host_only=True, src="cr-m2-evidence-lib P1 A2"),
    _t("ptx.host_only_phrase_not_info", "parse_cuobjdump_lptx", 1, "", "x does not contain device code\n",
       allow_host_only=True, src="cr-m2-evidence-lib P1 A2"),
    _t("ptx.host_only_with_elf_stdout", "parse_cuobjdump_lptx", 1, "ELF file    1: a.cubin\n",
       "cuobjdump info    : File 'x' does not contain device code\n", allow_host_only=True, src="cr-m2-evidence-lib P1 A2"),
    _t("ptx.host_only_extra_stderr", "parse_cuobjdump_lptx", 1, "",
       "cuobjdump info    : File 'x' does not contain device code\nSegmentation fault\n", allow_host_only=True,
       src="cr-m2-evidence-lib P1 A2"),
    _t("ptx.rc0_error_tag_with_ptx", "parse_cuobjdump_lptx", 0, "PTX file    1: a.ptx\n", "cuobjdump error : x\n",
       src="cr-m2-evidence-lib P1 minor 1"),
    # ---- CPU lists (L0254 `61,,120`; SWG_CPUS ranges m2-cp2-v4-xhost)
    _t("cpu.trailing_comma", "parse_cpu_list", "4,5,", src="lane contract"),
    _t("cpu.leading_comma", "parse_cpu_list", ",4", src="lane contract"),
    _t("cpu.double_comma", "parse_cpu_list", "4,,5", src="lane contract"),
    _t("cpu.arch_list_hole", "parse_cpu_list", "61,,120", src="L0254 `61,,120`"),
    _t("cpu.reversed", "parse_cpu_list", "9-4", src="lane contract"),
    _t("cpu.negative", "parse_cpu_list", "-1", src="lane contract"),
    _t("cpu.open_range", "parse_cpu_list", "4-", src="m2-evidence-lib"),
    _t("cpu.letters", "parse_cpu_list", "a", src="lane contract"),
    _t("cpu.empty", "parse_cpu_list", "", src="lane contract"),
    _t("cpu.space", "parse_cpu_list", "4, 5", src="m2-evidence-lib"),
    _t("cpu.leading_zero", "parse_cpu_list", "04", src="m2-evidence-lib"),
    _t("cpu.plus", "parse_cpu_list", "+4", src="m2-evidence-lib"),
    _t("cpu.duplicate", "parse_cpu_list", "4,4", src="m2-evidence-lib"),
    _t("cpu.overlap", "parse_cpu_list", "4-6,5", src="m2-evidence-lib"),
    _t("cpu.stride", "parse_cpu_list", "0-10:2", src="m2-evidence-lib"),
    _t("cpu.int", "parse_cpu_list", 4, src="m2-evidence-lib"),
    _t("cpu.none", "parse_cpu_list", None, src="m2-evidence-lib"),
    _t("cpu.two_newlines", "parse_cpu_list", "4\n\n", src="m2-evidence-lib"),
    _t("cpu.above_max", "parse_cpu_list", "4-12", max_cpu=11, src="m2-evidence-lib"),
    # ---- digests and receipt chains (L0244 zero/empty-digest receipts; E31 d; v4_receipt prior chain)
    _t("sha.str_input", "sha256_bytes", "abc", src="m2-evidence-lib (encoding ambiguity)"),
    _t("receipt.missing_step", "verify_receipt_chain", _rx(lambda E, rs: rs[:2]), src="L0244 receipts"),
    _t("receipt.extra_step", "verify_receipt_chain", _rx(lambda E, rs: None, expected=("build", "run")),
       src="L0244 receipts"),
    _t("receipt.reordered", "verify_receipt_chain", _rx(lambda E, rs: [rs[1], rs[0], rs[2]]), src="v4 prior chain"),
    _t("receipt.replayed_step", "verify_receipt_chain", _rx(lambda E, rs: [rs[0], rs[1], rs[1]]),
       src="v4 prior chain"),
    _t("receipt.edited_after_chain", "verify_receipt_chain", _rx(_edit_after_chain), src="v4 prior chain"),
    _t("receipt.relinked_middle", "verify_receipt_chain", _rx(_relink), src="v4 prior chain"),
    _t("receipt.first_prev_set", "verify_receipt_chain", _rx(_set(0, "prev_sha256", H64)), src="m2-evidence-lib"),
    _t("receipt.prev_missing", "verify_receipt_chain", _rx(lambda E, rs: rs[1].pop("prev_sha256")),
       src="m2-evidence-lib"),
    _t("receipt.rc_false", "verify_receipt_chain", _rx(_set(1, "rc", False)), src="L0244 bool-as-int"),
    _t("receipt.rc_1", "verify_receipt_chain", _rx(_set(1, "rc", 1)), src="L0244"),
    _t("receipt.zero_digest", "verify_receipt_chain", _rx(_set(2, "outputs_sha256", {"score/gate.json": "0" * 64})),
       src="L0244 zero digest"),
    _t("receipt.empty_file_digest", "verify_receipt_chain", _rx(_set(2, "outputs_sha256", {"score/gate.json": EMPTY})),
       src="L0244 empty digest"),
    _t("receipt.no_outputs", "verify_receipt_chain", _rx(_set(2, "outputs_sha256", {})), src="L0244 empty receipt"),
    _t("receipt.outputs_list", "verify_receipt_chain", _rx(_set(2, "outputs_sha256", [H64])), src="L0244 A2"),
    _t("receipt.unsafe_path", "verify_receipt_chain", _rx(_set(2, "outputs_sha256", {"../gate.json": H64})),
       src="m2-evidence-lib"),
    _t("receipt.abs_path", "verify_receipt_chain", _rx(_set(2, "outputs_sha256", {"/tmp/gate.json": H64})),
       src="m2-evidence-lib"),
    _t("receipt.upper_digest", "verify_receipt_chain", _rx(_set(2, "outputs_sha256", {"score/g.json": "A" * 64})),
       src="L0262 A1 64-hex"),
    _t("receipt.schema", "verify_receipt_chain", _rx(_set(0, "schema", "other")), src="m2-evidence-lib"),
    _t("receipt.not_dict", "verify_receipt_chain", _rx(lambda E, rs: [rs[0], "run", rs[2]]), src="L0244 A2"),
    _t("receipt.prev_unhashable", "verify_receipt_chain", _rx(_set(0, "note", float("nan"))), src="m2-evidence-lib"),
    _t("receipt.mixed_output_keys", "verify_receipt_chain", _rx(_set(2, "outputs_sha256", {1: H64, "a": H64})),
       src="m2-evidence-lib (non-str output path)"),
    _t("receipt.receipts_dict", "verify_receipt_chain", {"build": {}}, ["build"], src="m2-evidence-lib"),
    _t("receipt.empty_chain", "verify_receipt_chain", [], [], src="cr-m2-evidence-lib P1 A1"),
    _t("receipt.empty_receipts", "verify_receipt_chain", [], ["build"], src="cr-m2-evidence-lib P1 A1"),
    _t("receipt.empty_expected", "verify_receipt_chain", _rx(lambda E, rs: rs[:1], expected=()),
       src="cr-m2-evidence-lib P1 A1"),
    _t("receipt.single_nan", "verify_receipt_chain", _rx(lambda E, rs: (rs[0].update(note=NAN), rs[:1])[1],
                                                         expected=("build",)), src="cr-m2-evidence-lib P1 A1"),
    _t("receipt.last_nan", "verify_receipt_chain", _rx(_set(2, "note", NAN)), src="cr-m2-evidence-lib P1 A1"),
    _t("receipt.last_inf", "verify_receipt_chain", _rx(_set(2, "note", [INF])), src="cr-m2-evidence-lib P1 A1"),
    _t("receipt.last_surrogate", "verify_receipt_chain", _rx(_set(2, "note", "\ud800")), src="cr-m2-evidence-lib P1 A1"),
    _t("receipt.last_int_key", "verify_receipt_chain", _rx(_set(2, "extra", {1: "a"})), src="cr-m2-evidence-lib P1 A1"),
    _t("receipt.expected_dup", "verify_receipt_chain", _rx(lambda E, rs: None, expected=("build", "run", "run")),
       src="m2-evidence-lib"),
)

# =============================================================================================== CONTROLS (must accept)
CONTROLS = (
    _c("json.object", "loads_strict", '{"verdict":"PASS","n":3,"x":-0.0,"l":[1,2.5,null,true]}',
       expected={"verdict": "PASS", "n": 3, "x": -0.0, "l": [1, 2.5, None, True]}, src="positive"),
    _c("json.bytes_utf8", "loads_strict", '{"deg":"°"}'.encode("utf-8"), expected={"deg": "°"}, src="positive"),
    _c("json.big_exact_int", "loads_strict", "12345678901234567890", expected=12345678901234567890, src="positive"),
    _c("json.same_key_two_objects", "loads_strict", '[{"a":1},{"a":2}]', expected=[{"a": 1}, {"a": 2}], src="positive"),
    _c("jsonl.two_records", "loads_jsonl_strict", '{"a":1}\n{"a":2}\n', expected=[{"a": 1}, {"a": 2}], src="positive"),
    _c("dumps.ok", "dumps_strict", {"b": 1, "a": [0.5]}, expected='{\n "a": [\n  0.5\n ],\n "b": 1\n}\n', src="positive"),
    _c("kv.oracle_pin", "parse_kv_strict", "# comment\n\ntarball_sha256: 325c\nflags: -O\nempty:\n",
       expected={"tarball_sha256": "325c", "flags": "-O", "empty": ""}, src="cmake/oracle_pin.txt shape"),
    _c("kv.colon_in_value", "parse_kv_strict", "url: http://x:8/y\n", expected={"url": "http://x:8/y"}, src="positive"),
    _c("int.zero", "is_exact_int", 0, expected=True, src="positive"),
    _c("int.negative", "is_exact_int", -7, expected=True, src="positive"),
    _c("num.float", "is_exact_num", 0.5, expected=True, src="positive"),
    _c("num.int", "is_exact_num", -3, expected=True, src="positive"),
    _c("bool.false", "is_exact_bool", False, expected=True, src="positive"),
    _c("hex64.ok", "is_hex64", EMPTY, expected=True, src="positive"),
    _c("digest.ok", "is_real_digest", H64, expected=True, src="positive"),
    _c("str.ok", "is_nonempty_str", "x", expected=True, src="positive"),
    _c("eq.deep", "exact_equal", {"a": [1, 2.5, "x", None, True, {"b": -0.0}]},
       {"a": [1, 2.5, "x", None, True, {"b": -0.0}]}, expected=True, src="positive"),
    _c("eq.key_order", "exact_equal", {"a": 1, "b": 2}, {"b": 2, "a": 1}, expected=True, src="positive"),
    _c("diff.none", "diff_paths", [1, {"a": "x"}], [1, {"a": "x"}], expected=[], src="positive"),
    _c("dict.exact", "require_dict", {"verdict": "PASS"}, ("verdict",), expected={"verdict": "PASS"}, src="positive"),
    _c("dict.optional", "require_dict", {"verdict": "PASS"}, ("verdict",), optional_keys=("note",),
       expected={"verdict": "PASS"}, src="positive"),
    _c("dict.not_exact", "require_dict", {"verdict": "PASS", "x": 1}, ("verdict",), exact=False, src="positive"),
    _c("names.permuted", "check_exact_names", ["b", "a"], ["a", "b"], expected=[], src="positive"),
    _c("names.tuple_set", "check_exact_names", ("a", "b"), {"a", "b"}, expected=[], src="positive"),
    _c("unique.ok", "check_unique_strings", ["a", "b"], required=["b"], expected=[], src="positive"),
    _c("run.minimal", "run_json_ok", {"exit_code": 0, "norm_end": True}, expected=True, src="positive"),
    _c("run.full", "run_json_ok", {"exit_code": 0, "norm_end": True, "status": "ok", "severe": 0}, expected=True,
       src="positive"),
    _c("run.errors_none", "run_json_errors", {"exit_code": 0, "norm_end": True}, expected=[], src="positive"),
    _c("rc.zero", "rc_ok", 0, expected=True, src="positive"),
    _c("mutant.killed", "mutant_killed", 0, 10, 1, expected=True, src="positive"),
    _c("ctest.short_form", "parse_ctest_summary", "100% tests passed out of 20\n", expected_total=20,
       expected={"pct": 100, "failed": 0, "total": 20, "line": "100% tests passed out of 20"}, src="L0244 both forms"),
    _c("ctest.long_form", "parse_ctest_summary", "100% tests passed, 0 tests failed out of 26\n", required_min=26,
       expected={"pct": 100, "failed": 0, "total": 26, "line": "100% tests passed, 0 tests failed out of 26"},
       src="L0244 both forms"),
    _c("ctest.full_log", "parse_ctest_summary",
       "Test project /b\n    Start 1: a\n1/2 Test #1: a ................   Passed    0.01 sec\n"
       "    Start 2: b\n2/2 Test #2: b ................   Passed    0.02 sec\n\n"
       "100% tests passed, 0 tests failed out of 2\n\nTotal Test time (real) =   0.03 sec\n", require_test_lines=True,
       expected={"pct": 100, "failed": 0, "total": 2, "line": "100% tests passed, 0 tests failed out of 2"},
       src="positive"),
    _c("ptx.zero_empty", "parse_cuobjdump_lptx", 0, "", "", expected=0, src="positive"),
    _c("ptx.no_ptx_info_stderr", "parse_cuobjdump_lptx", 0, "", "cuobjdump info    : No PTX file found to list\n",
       expected=0, src="L0244/L0246 'No PTX file' is not PTX=1"),
    _c("ptx.no_ptx_info_stdout", "parse_cuobjdump_lptx", 0, "cuobjdump info : No PTX file found\n", "", expected=0,
       src="L0244/L0246 'No PTX file' is not PTX=1"),
    _c("ptx.one", "parse_cuobjdump_lptx", 0, "PTX file    1: x.sm_61.ptx\n", "", expected=1, src="positive"),
    _c("ptx.two_with_elf", "parse_cuobjdump_lptx", 0, "ELF file    1: a.cubin\nPTX file    1: a\nPTX file    2: b\n",
       "", expected=2, src="positive"),
    _c("ptx.host_only_allowed", "parse_cuobjdump_lptx", 255, "",
       "cuobjdump info    : File 'swangpu' does not contain device code\n", allow_host_only=True, expected=0,
       src="host-only Fortran swangpu"),
    _c("ptx.error_dir_in_path", "parse_cuobjdump_lptx", 0, "",
       "cuobjdump info    : No PTX file found to extract from '/tmp/error/libswg.so'.\n", expected=0,
       src="cr-m2-evidence-lib P1 minor 1"),
    _c("ptx.fatal_dir_in_ptx_name", "parse_cuobjdump_lptx", 0, "PTX file    1: /w/fatal/error/a.sm_61.ptx\n", "",
       expected=1, src="cr-m2-evidence-lib P1 minor 1"),
    _c("ptx.host_only_error_dir", "parse_cuobjdump_lptx", 255, "",
       "cuobjdump info    : File '/tmp/error/swangpu' does not contain device code\n", allow_host_only=True,
       expected=0, src="cr-m2-evidence-lib P1 minor 1"),
    _c("ptx.bytes", "parse_cuobjdump_lptx", 0, b"", b"", expected=0, src="positive"),
    _c("cpu.list", "parse_cpu_list", "4,5,10,11", expected=(4, 5, 10, 11), src="lane contract"),
    _c("cpu.ranges", "parse_cpu_list", "4-9,14-19", expected=tuple(range(4, 10)) + tuple(range(14, 20)),
       src="E35 sm120-host"),
    _c("cpu.zero", "parse_cpu_list", "0", expected=(0,), src="positive"),
    _c("cpu.sysfs_newline", "parse_cpu_list", "0-11\n", expected=tuple(range(12)), src="sysfs"),
    _c("cpu.unsorted", "parse_cpu_list", "10,4", expected=(4, 10), src="positive"),
    _c("sha.bytes", "sha256_bytes", b"", expected=EMPTY, src="positive"),
    _c("receipt.chain_ok", "verify_receipt_chain", lambda E: ((_chain(E), ["build", "run", "score"]), {}), expected=[],
       src="positive"),
)

# =============================================================================================== anti-pattern lint
GSM = "git show " + "main:"          # spelt in two pieces: this file is linted too
LINT_TAMPERS = (
    # python
    LintCase("py.json_load", "python", "import json\nd = json.load(open('gate.json'))\n", "raw-json-load", "E23a"),
    LintCase("py.json_loads_alias", "python", "import json as j\nd = j.loads(s)\n", "raw-json-load", "E23a"),
    LintCase("py.from_json_loads", "python", "from json import loads\nd = loads(s)\n", "raw-json-load", "E23a"),
    LintCase("py.from_json_star", "python", "from json import *\nd = loads(s)\n", "raw-json-load", "E23a"),
    LintCase("py.json_decoder", "python", "import json\nd = json.JSONDecoder().decode(s)\n", "raw-json-load", "E23a"),
    LintCase("py.json_decoder_module", "python", "import json.decoder\nd = json.decoder.JSONDecoder().decode(s)\n",
             "raw-json-load", "cr-m2-evidence-lib P1 minor 2"),
    LintCase("py.json_decoder_alias", "python", "import json.decoder as jd\nd = jd.JSONDecoder().decode(s)\n",
             "raw-json-load", "cr-m2-evidence-lib P1 minor 2"),
    LintCase("py.from_json_decoder", "python", "from json.decoder import JSONDecoder\nd = JSONDecoder().decode(s)\n",
             "raw-json-load", "cr-m2-evidence-lib P1 minor 2"),
    LintCase("py.private_loader_no_hook", "python",
             "import json\ndef ld(t):\n    return json.loads(t, parse_constant=float)\n", "raw-json-load",
             "cr-b5-block trap 4 (no object_pairs_hook)"),
    LintCase("py.isinstance_int", "python", "ok = isinstance(rc, int) and rc == 0\n", "isinstance-int-bool", "E31c"),
    LintCase("py.isinstance_int_float", "python", "ok = isinstance(v, (int, float)) and v > 0\n",
             "isinstance-int-bool", "L0244 bool-as-int"),
    LintCase("py.isinstance_pep604_int_float", "python", "ok = isinstance(v, int | float) and v > 0\n",
             "isinstance-int-bool", "cr-m2-evidence-lib P1 A3"),
    LintCase("py.isinstance_pep604_int_str", "python", "ok = isinstance(v, int | str)\n", "isinstance-int-bool",
             "cr-m2-evidence-lib P1 A3"),
    LintCase("py.isinstance_pep604_three", "python", "ok = isinstance(v, float | int | None)\n", "isinstance-int-bool",
             "cr-m2-evidence-lib P1 A3"),
    LintCase("py.isinstance_pep604_in_tuple", "python", "ok = isinstance(v, (str, float | int))\n",
             "isinstance-int-bool", "cr-m2-evidence-lib P1 A3"),
    LintCase("py.isinstance_integral", "python", "import numbers\nok = isinstance(v, numbers.Integral)\n",
             "isinstance-int-bool", "E31c"),
    LintCase("py.isinstance_guard_other_var", "python", "ok = isinstance(x, int) and not isinstance(y, bool)\n",
             "isinstance-int-bool", "m2-evidence-lib"),
    LintCase("py.isinstance_int_bool_tuple", "python", "ok = isinstance(x, (int, bool))\n", "isinstance-int-bool",
             "m2-evidence-lib"),
    LintCase("py.isinstance_or_guard", "python", "ok = isinstance(x, int) or not isinstance(x, bool)\n",
             "isinstance-int-bool", "m2-evidence-lib"),
    LintCase("py.eq_true", "python", "if d.get('pass') == True:\n    pass\n", "eq-bool-literal", "L0244 truthiness"),
    LintCase("py.ne_false", "python", "ok = d['norm_end'] != False\n", "eq-bool-literal", "L0244"),
    LintCase("py.true_eq_left", "python", "ok = True == d['x']\n", "eq-bool-literal", "L0244"),
    LintCase("py.eq_false_chain", "python", "ok = 0 < n == False\n", "eq-bool-literal", "m2-evidence-lib"),
    LintCase("py.git_show_main_str", "python", f"cmd = '{GSM}tests/x.py'\n", "git-show-main", "E31b"),
    LintCase("py.git_show_main_argv", "python", "subprocess.run(['git', 'show', 'main:tests/x.py'])\n",
             "git-show-main", "E31b"),
    LintCase("py.git_show_main_fstring", "python", "subprocess.run(['git', 'show', f'main:{p}'])\n", "git-show-main",
             "E31b"),
    LintCase("py.git_show_origin_main", "python", "subprocess.run(['git', 'show', 'origin/main:x'])\n",
             "git-show-main", "E31b"),
    LintCase("py.syntax_error", "python", "def f(:\n    pass\n", "syntax", "lane contract"),
    LintCase("py.trailing_ws", "python", "x = 1 \n", "whitespace", "git diff --check"),
    LintCase("py.conflict_marker", "python", "x = 1\n<<<<<<< HEAD\n", "syntax", "git diff --check"),
    # shell
    LintCase("sh.stale_gate_json", "shell",
             'python3 tests/x/score.py --out "$W/gate.json" || true\ngrep -q PASS "$W/gate.json"\n',
             "stale-gate-json", "E31a / cr-b5-block trap 1"),
    LintCase("sh.stale_gate_json_py_var", "shell",
             '"$PY" tests/x/gate_summary.py --root "$G" || true\nv=$(cat "$G/gate.json")\n', "stale-gate-json", "E31a"),
    LintCase("sh.stale_gate_json_colon", "shell", 'python3 judge.py || :\njq .verdict gate.json\n', "stale-gate-json",
             "E31a"),
    LintCase("sh.stale_rm_after", "shell",
             'python3 score.py || true\ngrep PASS gate.json\nrm -f gate.json\n', "stale-gate-json", "E31a"),
    LintCase("sh.rm_other_gate_json", "shell",
             'rm -f other_gate.json\npython3 score.py || true\ngrep PASS gate.json\n', "stale-gate-json",
             "cr-m2-evidence-lib P1 minor 3"),
    LintCase("sh.rm_gate_json_bak", "shell",
             'rm -f "$W/gate.json.bak"\npython3 score.py --out "$W/gate.json" || true\ngrep PASS "$W/gate.json"\n',
             "stale-gate-json", "cr-m2-evidence-lib P1 minor 3"),
    LintCase("sh.git_show_main", "shell", f"{GSM}scripts/gate.sh > /tmp/base.sh\n", "git-show-main", "E31b"),
    LintCase("sh.embedded_json_load", "shell",
             "python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))[\"v\"])' x.json\n", "raw-json-load",
             "E23a"),
    LintCase("sh.embedded_eq_true", "shell", "python3 - <<EOF\nok = d['pass'] == True\nEOF\n", "eq-bool-literal",
             "L0244"),
    LintCase("sh.embedded_isinstance", "shell", "python3 - <<EOF\nok = isinstance(v, int)\nEOF\n",
             "isinstance-int-bool", "E31c"),
    LintCase("sh.trailing_ws", "shell", "echo hi \n", "whitespace", "git diff --check"),
    LintCase("sh.syntax_error", "shell", "if then fi\n", "bash-n", "lane contract (bash -n, pre_critic.sh only)"),
)

LINT_CONTROLS = (
    LintCase("py.strict_loader", "python", "from tests.lib.swg_evidence import load_strict\nd = load_strict(p)\n", None,
             "positive"),
    LintCase("py.type_is_int", "python", "ok = type(x) is int and x == 0\n", None, "positive"),
    LintCase("py.isinstance_guarded", "python", "ok = isinstance(x, int) and not isinstance(x, bool)\n", None,
             "positive"),
    LintCase("py.isinstance_guard_first", "python", "ok = not isinstance(x, bool) and isinstance(x, (int, float))\n",
             None, "positive"),
    LintCase("py.isinstance_guard_outer", "python",
             "ok = not isinstance(x, bool) and (isinstance(x, int) or isinstance(x, float))\n", None, "positive"),
    LintCase("py.isinstance_type_guard", "python", "ok = isinstance(x, int) and type(x) is not bool\n", None,
             "positive"),
    LintCase("py.isinstance_early_return", "python",
             "def f(x):\n    if isinstance(x, bool):\n        return False\n    return isinstance(x, int)\n", None,
             "positive"),
    LintCase("py.isinstance_elif", "python",
             "if isinstance(x, bool):\n    pass\nelif isinstance(x, int):\n    pass\n", None, "positive"),
    LintCase("py.isinstance_ifexp", "python", "ok = False if isinstance(x, bool) else isinstance(x, int)\n", None,
             "positive"),
    LintCase("py.isinstance_comprehension", "python",
             "ok = all(isinstance(v, int) and not isinstance(v, bool) for v in xs)\n", None, "positive"),
    LintCase("py.isinstance_float_only", "python", "ok = isinstance(x, float)\n", None, "positive"),
    LintCase("py.is_true", "python", "ok = d.get('norm_end') is True and d.get('x') is not False\n", None, "positive"),
    LintCase("py.strings_are_not_code", "python", "msg = 'never json.load(f) or x == True or isinstance(x, int)'\n",
             None, "positive"),
    LintCase("py.pinned_base", "python", "BASE = 'a1b2c3d'\ncmd = ['git', 'show', BASE + ':x']\n", None, "positive"),
    LintCase("py.pragma", "python",
             "import json\nd = json.loads(s)  # pre_critic: allow(raw-json-load)\n", None, "explicit, reviewable waiver"),
    LintCase("sh.rm_before", "shell",
             'rm -f -- "$W/gate.json"\npython3 tests/x/score.py --out "$W/gate.json" || true\n'
             'grep -q PASS "$W/gate.json"\n', None, "E31a fix"),
    LintCase("sh.rm_same_line", "shell", 'rm -f gate.json; python3 score.py || true; grep PASS gate.json\n', None,
             "E31a fix"),
    LintCase("sh.rm_bare_gate_json_eol", "shell", 'rm -f gate.json\npython3 score.py || true\ngrep PASS gate.json\n',
             None, "E31a fix"),
    LintCase("sh.rm_gate_json_braced", "shell",
             'rm -f -- "${W}"/gate.json\npython3 score.py || true\ngrep PASS "$W"/gate.json\n', None, "E31a fix"),
    LintCase("py.isinstance_pep604_guarded", "python", "ok = not isinstance(v, bool) and isinstance(v, int | float)\n",
             None, "positive"),
    LintCase("py.isinstance_pep604_float_str", "python", "ok = isinstance(v, float | str)\n", None, "positive"),
    LintCase("sh.benign_or_true", "shell", 'rmdir "$G/runs" 2>/dev/null || true\necho "see gate.json"\n', None,
             "positive"),
    LintCase("sh.pinned_base", "shell", 'git show "$BASE_SHA":tests/x.py > /tmp/base.py\n', None, "E31b fix"),
    LintCase("sh.comment", "shell", "# never json.load(f) here, never == True\necho ok\n", None, "positive"),
)


# =============================================================================================== replay
def _call(fn, v, E):
    args, kw = v.args, v.kwargs
    if len(args) == 1 and callable(args[0]) and not isinstance(args[0], (str, bytes, dict, list, tuple)):
        args, kw = args[0](E)
    return fn(*args, **kw)


def _rejected(mode, outcome):
    kind, val = outcome
    if mode == "raises":
        return kind == "raise" and isinstance(val, (ValueError, TypeError))
    if mode == "false":
        return kind == "return" and val is False
    if mode == "errors":
        return kind == "return" and type(val) is list and len(val) > 0
    raise KeyError(mode)


def replay(E, impl=None, helpers=None):
    """Replay TAMPERS and CONTROLS against module E (tests.lib.swg_evidence or a compatible scorer module).
    impl: {helper name: callable} overrides; helpers: restrict to these helper names.  Returns
    {"total", "killed", "survivors": [names], "controls_total", "controls_failed": [names], "crashes": [str]}."""
    impl = impl or {}
    surv, cfail, crashes, total, killed, ctot = [], [], [], 0, 0, 0
    for v in TAMPERS:
        if helpers is not None and v.helper not in helpers:
            continue
        fn = impl.get(v.helper) or getattr(E, v.helper)
        total += 1
        try:
            out = ("return", _call(fn, v, E))
        except Exception as e:                       # noqa: BLE001 - classified below
            out = ("raise", e)
            if not isinstance(e, (ValueError, TypeError)):
                crashes.append(f"{v.name}: {type(e).__name__}: {str(e)[:80]}")
        if _rejected(REJECT_MODE[v.helper], out):
            killed += 1
        else:
            surv.append(v.name)
    for v in CONTROLS:
        if helpers is not None and v.helper not in helpers:
            continue
        fn = impl.get(v.helper) or getattr(E, v.helper)
        ctot += 1
        try:
            got = _call(fn, v, E)
        except Exception as e:                       # noqa: BLE001
            cfail.append(f"{v.name}: raised {type(e).__name__}: {str(e)[:80]}")
            continue
        mode = REJECT_MODE[v.helper]
        if mode == "false" and got is not True and v.expected is ANY:
            cfail.append(f"{v.name}: returned {got!r}")
        elif mode == "errors" and got != [] and v.expected is ANY:
            cfail.append(f"{v.name}: returned {got!r}"[:120])
        elif v.expected is not ANY and not _same(got, v.expected):
            cfail.append(f"{v.name}: returned {str(got)[:60]!r} != expected {str(v.expected)[:60]!r}")
    return {"total": total, "killed": killed, "survivors": surv, "controls_total": ctot, "controls_failed": cfail,
            "crashes": crashes}


def _same(a, b):
    """Type-exact equality for control results (tuples allowed), independent of the module under test."""
    if type(a) is not type(b):
        return False
    if type(a) in (list, tuple):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if type(a) is dict:
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if type(a) is float:
        return repr(a) == repr(b)
    return a == b
