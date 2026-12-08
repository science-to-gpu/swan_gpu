#!/usr/bin/env python3
"""Scorer of scripts/gate_m1b_math.sh (lane m1b-math): turns the checker outputs into gate.json.

The verdict is PASS only if every check below holds on the real outputs AND the scorer's own
self-test holds: each result mutation of gate_mutants.JSON_KINDS (the Astra pass-2 false-PASS probes
at scoring level) must make exactly its expected checks fail. `evaluate()` is a pure function of the
loaded inputs, so the self-test runs the very code that produced the verdict.

Pre-registered constants (pinned serial oracle bbd80445..., deck haringvliet01, iteration 2; observer
proven byte-identical on the hotfile by tests/math/har_observer.py):
"""
import argparse
import copy
import datetime
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gate_mutants  # noqa: E402

# Haringvliet iteration-2 replay census (visits per group; swcap_words = sum of ISSTOP over SWCAP visits).
HAR_ITER2_CENSUS = {
    "msc": 32,
    "levels": 585,
    "visits": 19447,
    "swcap_words": 622304,
    "swcap_active": 19447,
    "sintgrl_sigm_active": 19447,
    "sintgrl_biph_active": 4965,
    "frabre_active": 19447,
    "dia_active": 19439,
    "dcta_active": 9632,
}
# Compared words per case (B=1) of every fidelity row of bench_math_cuda.
FID_COUNTS_B1 = {
    "fid_wcap_full_vs_serial": 622304,
    "fid_wcap_frozenP_vs_serial": 622304,
    "fid_wcap_flat_full_vs_serial": 622304,
    "fid_wcap_flat_frozenP_vs_serial": 622304,
    "fid_sintgrl_sigm_vs_serial": 19447,
    "fid_sintgrl_biph_vs_serial": 4965,
    "fid_frabre_vs_serial": 19447,
    "fid_dia_vs_serial": 19439,
    "fid_dcta_vs_serial": 9632,
    "fid_combined_per_pt_vs_serial": 72930,
}
FLAT_VS_LEVEL = (
    ("fid_wcap_flat_full_vs_serial", "fid_wcap_full_vs_serial"),
    ("fid_wcap_flat_frozenP_vs_serial", "fid_wcap_frozenP_vs_serial"),
)
BATCHES = (("B1", 1), ("B8", 8))
RECORDED_FNS = ("tanhf", "expf", "logf", "sinf", "powf")
# A call site with at least this many calls on a deck is "hot" there and needs HOT_MIN_RECORDS records.
HOT_MIN_CALLS = 100000
HOT_MIN_RECORDS = 1000

# Negatives the gate shell must have executed and verified (name -> written to --negatives when killed).
NEGATIVES_ALWAYS = (
    "pin.bad_name", "pin.trailing_garbage", "pin.empty_hex", "pin.bad_offset", "pin.mxcsr_garbage",
    "pin.duplicate_key",
    "diag.selftest",
    "cpu.table1ulp", "cpu.nan_to_zero", "cpu.negzero_flip",
    "cuda.table1ulp", "cuda.nan_to_zero", "cuda.negzero_flip",
    "bench.strict.zero_flat", "bench.prod.zero_flat", "bench.strict.skip_flat", "bench.strict.zero_timed",
    "bench.replay_msc31", "bench.replay_no_dcta",
    "cpu.site.har_no_e3ef6", "cuda.site.har_no_e3ef6",
)
NEGATIVES_FULL = (
    "cpu.site.can_no_ccfeb", "cuda.site.can_no_ccfeb",
    "cpu.site.can_no_e3ef6", "cuda.site.can_no_e3ef6",
)

# Scorer self-test: mutation -> (mutated input, checks that must fail, exactly).
SELFTEST = {
    "bench_flat_mismatch": ("bench_strict", {"bench.strict.exact", "bench.strict.flat_equals_levels"}),
    "bench_flat_missing": ("bench_strict", {"bench.strict.counts", "bench.strict.exact",
                                            "bench.strict.unwritten", "bench.strict.flat_equals_levels"}),
    "bench_flat_differs": ("bench_prod", {"bench.prod.flat_equals_levels"}),
    "bench_no_dcta": ("bench_strict", {"bench.strict.census", "bench.strict.counts"}),
    "bench_msc31": ("bench_strict", {"bench.strict.census"}),
    "acc_drop_har_e3ef6": ("cuda_acc", {"sites.cuda.required", "sites.cuda.census", "sites.hot_rule",
                                        "sites.cpu.required"}),
    "acc_drop_can_ccfeb": ("cuda_acc", {"sites.cuda.required", "sites.cuda.census", "sites.hot_rule",
                                        "sites.cpu.required"}),
    "acc_drop_requirement": ("cuda_acc", {"sites.cuda.decks"}),
}
SELFTEST_FULL_ONLY = {"acc_drop_can_ccfeb"}


def parse_cpu_log(text):
    rows = {"strict": {}, "rec": {}}
    site_lines = []
    for line in text.splitlines():
        m = re.match(
            r"^(strict|rec)\.(\w+)\s+total=(\d+)\s+exact_mismatch=(\d+)\s+nan_vs_num=(\d+)\s+"
            r"negzero_mismatch=(\d+)\s+nan_payload_diff=(\d+)\s+max_ulp=(\d+)\s+"
            r"hash_ref=(0x[0-9a-f]+)\s+hash_got=(0x[0-9a-f]+)$",
            line,
        )
        if m:
            rows[m.group(1)][m.group(2)] = {
                "total": int(m.group(3)),
                "exact_mismatches": int(m.group(4)),
                "nan_vs_num": int(m.group(5)),
                "negzero_mismatch": int(m.group(6)),
                "nan_payload_diff": int(m.group(7)),
                "hash_ref": m.group(9),
                "hash_got": m.group(10),
            }
            continue
        m = re.match(
            r"^# deck_site_check deck=(\w+) fn=(\w+) site=(0x[0-9a-f]+) got=(\d+) min=(\d+) (OK|FAIL)$", line)
        if m:
            site_lines.append((m.group(1), m.group(2), m.group(3), int(m.group(4)), int(m.group(5)), m.group(6)))
    return rows, site_lines


def parse_calls_tsv(path):
    """interpose_libm TSV -> {(fn, '0x<off>'): (calls, captured_records)} for the recorded functions."""
    sites = {}
    with open(path) as f:
        lines = f.read().splitlines()
    cols = lines[1].split("\t")
    i_fn, i_off, i_cnt = cols.index("func"), cols.index("exe_offset"), cols.index("count")
    i_cap, i_rare = cols.index("cap_written"), cols.index("cap_rare")
    for line in lines[2:]:
        p = line.split("\t")
        if p[i_fn] not in RECORDED_FNS:
            continue
        key = (p[i_fn], "0x%x" % int(p[i_off], 16))
        calls, cap = sites.get(key, (0, 0))
        sites[key] = (calls + int(p[i_cnt]), cap + int(p[i_cap]) + int(p[i_rare]))
    return sites


def parse_requirements(specs):
    reqs = []
    for s in specs:
        deck, fn, off, minc = s.split(":")
        reqs.append((deck, fn, "0x%x" % int(off, 16), int(minc)))
    return reqs


def clean(d):
    return (isinstance(d, dict) and d.get("exact_mismatches") == 0 and d.get("nan_vs_num") == 0
            and d.get("nan_payload_diff") == 0 and d.get("total", 0) > 0)


def evaluate(inp):
    """Returns {check_id: detail} of every FAILED check (empty = all checks hold)."""
    failed = {}

    def fail(cid, detail):
        failed.setdefault(cid, []).append(detail)

    cuda_acc, cpu_rows, cpu_sites = inp["cuda_acc"], inp["cpu_rows"], inp["cpu_sites"]
    res = cuda_acc.get("results", {})

    # --- strict device math vs host libm, cpu == cuda (raw 32-bit hashes) ---
    if cuda_acc.get("strict_pass") is not True:
        fail("cuda.strict_pass", "strict_pass is not true")
    for fn, gkey in (("tanhf", "strict.tanhf.all"), ("expf", "strict.expf.all"), ("logf", "strict.logf.all"),
                     ("sinf", "strict.sinf.all"), ("powf", "strict.powf.stress"), ("powi", "strict.powi")):
        c, g = cpu_rows["strict"].get(fn), res.get(gkey)
        if not clean(c) or not clean(g):
            fail("cpu_cuda.raw_bit_equal", f"{fn}: mismatches or missing row")
        elif not (c["hash_ref"] == c["hash_got"] == g["hash_got"] == g["hash_ref"] and c["total"] == g["total"]):
            fail("cpu_cuda.raw_bit_equal", f"{fn}: cpu/cuda/host hashes or totals differ")
    for fn in ("tanhf", "expf", "logf", "sinf"):
        c, g = cpu_rows["rec"].get(fn), res.get(f"strict.{fn}.recorded")
        if not clean(c) or not clean(g):
            fail("cpu_cuda.recorded_equal", f"{fn}: recorded mismatches or missing row")
        elif not (c["hash_ref"] == c["hash_got"] == g["hash_got"] == g["hash_ref"] and c["total"] == g["total"]):
            fail("cpu_cuda.recorded_equal", f"{fn}: cpu/cuda recorded hashes or totals differ")
    if not clean(res.get("strict.powf.recorded")):
        fail("cpu_cuda.recorded_equal", "powf: recorded mismatches or missing row")

    # --- real Haringvliet iteration-2 replay, both AOT profiles ---
    for prof in ("strict", "prod"):
        bj = inp[f"bench_{prof}"]
        pre = f"bench.{prof}"
        chk = bj.get("checks", {})
        if not (bj.get("profile") == prof and bj.get("verdict") == "PASS" and bj.get("mutant") == "none"
                and chk.get("count_errors") == 0):
            fail(f"{pre}.verdict", f"profile/verdict/mutant/count_errors: {bj.get('profile')}/{bj.get('verdict')}/"
                                   f"{bj.get('mutant')}/{chk.get('count_errors')}")
        if bj.get("replay_real_haringvliet") != HAR_ITER2_CENSUS:
            fail(f"{pre}.census", f"replay census {bj.get('replay_real_haringvliet')} != pre-registered")
        if chk.get("unwritten") != 0:
            fail(f"{pre}.unwritten", f"checks.unwritten={chk.get('unwritten')}")
        if chk.get("flat_vs_levels") != 0 or chk.get("timed_diffs") != 0:
            fail(f"{pre}.flat_equals_levels", f"checks flat_vs_levels={chk.get('flat_vs_levels')} "
                                              f"timed_diffs={chk.get('timed_diffs')}")
        if prof == "strict" and chk.get("serial_mismatch") != 0:
            fail(f"{pre}.exact", f"checks.serial_mismatch={chk.get('serial_mismatch')}")
        for bkey, bmul in BATCHES:
            sl = bj.get("haringvliet_slice", {}).get(bkey, {})
            for key, n1 in FID_COUNTS_B1.items():
                fd = sl.get(key)
                if not isinstance(fd, dict) or fd.get("count") != n1 * bmul:
                    fail(f"{pre}.counts", f"{bkey}.{key}: count {fd.get('count') if isinstance(fd, dict) else None}"
                                          f" != {n1 * bmul}")
                if not isinstance(fd, dict) or fd.get("unwritten") != 0:
                    fail(f"{pre}.unwritten", f"{bkey}.{key}: unwritten words or missing row")
                if prof == "strict" and (not isinstance(fd, dict) or fd.get("mismatches") != 0
                                         or fd.get("nan_vs_num") != 0 or fd.get("max_ulp") != 0):
                    fail(f"{pre}.exact", f"{bkey}.{key}: not bit-identical to serial or missing row")
            # The flat-residual launch runs the same kernel on the same inputs: its comparison with
            # serial must be identical to the level-scheduled one (exact max ULP in prod, 0 in strict).
            for fkey, lkey in FLAT_VS_LEVEL:
                fd, ld = sl.get(fkey), sl.get(lkey)
                if not isinstance(fd, dict) or not isinstance(ld, dict) or any(
                        fd.get(k) != ld.get(k) or fd.get(k) is None
                        for k in ("count", "mismatches", "nan_vs_num", "max_ulp", "max_rel_err")):
                    fail(f"{pre}.flat_equals_levels", f"{bkey}: {fkey} != {lkey}")
            wd = sl.get("flat_vs_levels_word_diffs", {})
            if wd.get("full") != 0 or wd.get("frozenP") != 0 or sl.get("timed_output_word_diffs") != 0:
                fail(f"{pre}.flat_equals_levels", f"{bkey}: flat/level or timed-output word diffs")

    # --- per-deck hot call-site coverage ---
    reqs, tsvs = inp["requirements"], inp["deck_tsvs"]
    decks = list(tsvs.keys())
    want_req_strs = [f"{d}:{fn}:{off}:{m}" for d, fn, off, m in reqs]
    if cuda_acc.get("decks") != decks or cuda_acc.get("deck_site_requirements") != want_req_strs:
        fail("sites.cuda.decks", "decks or requirement list of test_math_cuda differ from the gate's")
    if sorted({r[0] for r in reqs}) != sorted(decks):
        fail("sites.cuda.decks", "a deck has no requirement")
    by_deck = cuda_acc.get("recorded_site_counts_by_deck", {})

    def got_count(deck, fn, off):
        return by_deck.get(deck, {}).get(fn, {}).get(off, 0)

    for deck, fn, off, minc in reqs:
        if got_count(deck, fn, off) < minc:
            fail("sites.cuda.required", f"{deck}:{fn}@{off}: {got_count(deck, fn, off)} < {minc}")
    for deck, sites in tsvs.items():
        for (fn, off), (calls, cap) in sites.items():
            got = got_count(deck, fn, off)
            if got != cap:
                fail("sites.cuda.census", f"{deck}:{fn}@{off}: {got} records != {cap} captured by the interposer")
            if calls >= HOT_MIN_CALLS and got < HOT_MIN_RECORDS:
                fail("sites.hot_rule", f"{deck}:{fn}@{off}: {calls} calls but {got} records")
        for fn, smap in by_deck.get(deck, {}).items():
            for off in smap:
                if (fn, off) not in sites:
                    fail("sites.cuda.census", f"{deck}:{fn}@{off}: records of a site the interposer never saw")
    for deck in by_deck:
        if deck not in tsvs:
            fail("sites.cuda.census", f"unexpected deck {deck}")
    cpu_site_map = {(d, fn, off): (got, minc, st) for d, fn, off, got, minc, st in cpu_sites}
    if len(cpu_sites) != len(reqs):
        fail("sites.cpu.required", f"{len(cpu_sites)} deck_site_check lines != {len(reqs)} requirements")
    for deck, fn, off, minc in reqs:
        line = cpu_site_map.get((deck, fn, off))
        if line is None or line[2] != "OK" or line[1] != minc or line[0] < minc:
            fail("sites.cpu.required", f"{deck}:{fn}@{off}: no passing CPU deck_site_check")
        elif line[0] != got_count(deck, fn, off):
            fail("sites.cpu.required", f"{deck}:{fn}@{off}: CPU saw {line[0]} records, CUDA {got_count(deck, fn, off)}")

    # --- negatives executed by the gate shell ---
    want_neg = set(NEGATIVES_ALWAYS) | (set() if inp["fast"] else set(NEGATIVES_FULL))
    if set(inp["negatives"]) != want_neg:
        fail("negatives.complete", f"missing={sorted(want_neg - set(inp['negatives']))} "
                                   f"unexpected={sorted(set(inp['negatives']) - want_neg)}")
    return failed


def selftest(inp):
    """Every result mutation must fail exactly its expected checks. Returns (ok, report)."""
    report, ok = {}, True
    for kind, (target, want) in SELFTEST.items():
        if kind in SELFTEST_FULL_ONLY and inp["fast"]:
            continue
        mutated = dict(inp)
        mutated[target] = copy.deepcopy(inp[target])
        gate_mutants.JSON_KINDS[kind](mutated[target])
        got = set(evaluate(mutated).keys())
        report[kind] = {"failed_checks": sorted(got), "expected": sorted(want), "killed": got == want}
        ok = ok and got == want
    return ok, report


def main():
    ap = argparse.ArgumentParser()
    for name in ("out", "commit", "dirty", "fast", "exe-sha", "fma-count", "libm-sha", "libgf-sha",
                 "strict-bid", "prod-bid", "prod-wcap-fp64", "har-sha", "har-calls", "har-mxcsr",
                 "cpu-log", "cuda-acc", "bench-strict", "bench-prod", "idle-log", "negatives"):
        ap.add_argument("--" + name, required=True)
    ap.add_argument("--can-sha", default="")
    ap.add_argument("--can-calls", default="0")
    ap.add_argument("--deck-tsv", action="append", default=[], help="<deck>=<calls.tsv>, gate order")
    ap.add_argument("--require", action="append", default=[], help="<deck>:<fn>:0x<off>:<min>, gate order")
    a = ap.parse_args()

    cpu_rows, cpu_sites = parse_cpu_log(open(a.cpu_log).read())
    inp = {
        "fast": bool(int(a.fast)),
        "cpu_rows": cpu_rows,
        "cpu_sites": cpu_sites,
        "cuda_acc": json.load(open(a.cuda_acc)),
        "bench_strict": json.load(open(a.bench_strict)),
        "bench_prod": json.load(open(a.bench_prod)),
        "requirements": parse_requirements(a.require),
        "deck_tsvs": {s.split("=", 1)[0]: parse_calls_tsv(s.split("=", 1)[1]) for s in a.deck_tsv},
        "negatives": [l.split("\t")[0] for l in open(a.negatives).read().splitlines() if l.strip()],
    }
    failed = evaluate(inp)
    # The self-test is only meaningful on outputs that pass: mutations of a failing run prove nothing.
    st_ok, st_report = selftest(inp) if not failed else (False, {})
    if not failed and not st_ok:
        failed["scorer.selftest"] = [f"{k}: failed {v['failed_checks']} expected {v['expected']}"
                                     for k, v in st_report.items() if not v["killed"]]
    verdict = "PASS" if not failed else "FAIL"

    idle_lines = [l.strip() for l in open(a.idle_log).read().splitlines() if l.strip()]
    neg_detail = dict((l.split("\t") + [""])[:2] for l in open(a.negatives).read().splitlines() if l.strip())
    strict_keys = ("cuda.strict_pass", "cpu_cuda.raw_bit_equal", "cpu_cuda.recorded_equal")
    replay_keys = ("bench.strict.verdict", "bench.strict.census", "bench.strict.counts", "bench.strict.exact",
                   "bench.strict.unwritten", "bench.strict.flat_equals_levels")
    gate = {
        "schema": "swg-gate-m1b-math 3",
        "utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "commit": a.commit,
        "dirty": int(a.dirty) > 0,
        "fast_mode": inp["fast"],
        "verdict": verdict,
        "failed_checks": failed,
        "oracle_pin": {
            "exe_sha256": a.exe_sha,
            "libm_sha256": a.libm_sha,
            "libgfortran_sha256": a.libgf_sha,
            "swan_exe_fma_insns": int(a.fma_count),
            "mxcsr_header": a.har_mxcsr,
        },
        "aot_profiles": {
            "strict_build_id": a.strict_bid,
            "prod_build_id": a.prod_bid,
            "distinct_build_ids": a.strict_bid != a.prod_bid,
            "prod_wcap_fp64_sass_ops": int(a.prod_wcap_fp64),
        },
        "interpose": {
            "mxcsr_powf_minsub_preserved": True,
            "haringvliet01": {"hotfile_sha256": a.har_sha, "bit_identical": True,
                              "intercepted_calls": int(a.har_calls)},
            "canairy_parent": {"hotfile_sha256": a.can_sha, "bit_identical": True,
                               "intercepted_calls": int(a.can_calls)} if a.can_sha else None,
        },
        "idle_preflight": idle_lines,
        "cpu_strict": cpu_rows["strict"],
        "cpu_recorded": cpu_rows["rec"],
        "cpu_cuda_strict_raw_bit_equal": not any(k in failed for k in strict_keys),
        "strict_real_haringvliet_replay_exact": not any(k in failed for k in replay_keys),
        "replay_census_preregistered": HAR_ITER2_CENSUS,
        "deck_site_requirements": a.require,
        "hot_site_rule": {"min_calls": HOT_MIN_CALLS, "min_records": HOT_MIN_RECORDS},
        "cuda_accuracy": inp["cuda_acc"],
        "cuda_benchmark_strict": inp["bench_strict"],
        "cuda_benchmark_prod": inp["bench_prod"],
        "negatives": neg_detail,
        "scorer_selftest": st_report,
        "mutants": {
            "cpu_killed": [m for m in ("table1ulp", "nan_to_zero", "negzero_flip") if f"cpu.{m}" in neg_detail],
            "cuda_killed": [m for m in ("table1ulp", "nan_to_zero", "negzero_flip") if f"cuda.{m}" in neg_detail],
        },
        "disk_check": "PASS",
    }
    with open(a.out, "w") as f:
        json.dump(gate, f, indent=2)
    for cid, details in failed.items():
        for d in details[:8]:
            print(f"SCORE_FAIL {cid}: {d}")
    print(f"[gate] wrote {a.out} verdict={verdict} negatives={len(neg_detail)} "
          f"scorer_selftest={sum(1 for v in st_report.values() if v['killed'])}/{len(st_report)}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
