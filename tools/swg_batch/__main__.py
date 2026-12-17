"""CLI of swg_batch: `swg-batch {swanrun,run,compare,selftest}` (see `swg-batch <cmd> --help`)."""

import argparse
import os
import sys
import unittest

if not __package__:
    _TOOLS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _TOOLS_DIR not in sys.path:
        sys.path.insert(0, _TOOLS_DIR)
    __package__ = "swg_batch"  # noqa: A001 - run as a script: resolve the relative imports below

from . import __version__  # noqa: E402
from .manifest import discover_cases_dir, discover_cases_glob, expand_template, load_manifest  # noqa: E402
from .runner import Batch, build_plan, compare_trees  # noqa: E402
from .swanrun import (EXIT_FAIL, EXIT_OK, EXIT_USAGE, BatchError, atomic_write_json, dumps_json,  # noqa: E402
                      report_swanrun, resolve_exe, swanrun)


def _default_swangpu():
    return os.environ.get("SWG_SWANGPU") or "swangpu"


def _default_serve(swangpu):
    if os.environ.get("SWG_SERVE"):
        return os.environ["SWG_SERVE"]
    if swangpu and os.sep in swangpu:  # build tree layout: <build>/host/swangpu next to <build>/swg-serve
        cand = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(swangpu))), "swg-serve")
        if os.path.isfile(cand):
            return cand
    return "swg-serve"


def _timeout(v):
    x = float(v)
    if not (x > 0) or x != x or x == float("inf"):
        raise argparse.ArgumentTypeError("timeout must be a positive number of seconds")
    return x


def _pos_int(v):
    x = int(v)
    if x < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return x


def cmd_swanrun(a):
    code, receipt = swanrun(a.input, a.swangpu, a.workdir, a.backend, a.fallback, a.timeout, a.keep_input, a.force,
                            a.json_receipt, a.quiet)
    report_swanrun(code, receipt)
    return code


def _load_cases(a, out_real):
    excl = [out_real]
    if a.template:
        if not a.matrix:
            raise BatchError("--template needs --matrix")
        return expand_template(a.template, a.matrix, a.files_dir)
    if a.matrix or a.files_dir:
        raise BatchError("--matrix / --files-dir need --template")
    if a.cases_dir:
        return discover_cases_dir(a.cases_dir, excl)
    if a.cases_glob:
        return discover_cases_glob(a.cases_glob, excl)
    return load_manifest(a.manifest, excl)


def cmd_run(a):
    out_real = os.path.realpath(a.out_dir)
    try:
        cases = _load_cases(a, out_real)
        swangpu = resolve_exe(a.swangpu, "swangpu") if not a.dry_run or os.path.exists(a.swangpu or "") else a.swangpu
        serve_exe = None
        if a.mode != "cli":
            cand = a.swg_serve or _default_serve(a.swangpu)
            try:
                serve_exe = resolve_exe(cand, "swg-serve")
            except BatchError:
                if a.mode == "serve" and not a.dry_run:
                    raise
        plan, err = build_plan(cases, a.mode, serve_exe is not None or a.dry_run)
        if err:
            raise BatchError(err, "plan")
    except BatchError as e:
        print(f"[swg-batch run] FAIL ({e.kind}): {e}", file=sys.stderr)
        return EXIT_USAGE
    if a.dry_run:
        plan["swangpu"], plan["swg_serve"], plan["out_dir"] = swangpu, serve_exe, out_real
        sys.stdout.write(dumps_json(plan))
        return EXIT_OK
    os.makedirs(out_real, exist_ok=True)
    atomic_write_json(os.path.join(out_real, "batch_plan.json"), plan)
    batch = Batch(cases, plan, a, out_real, swangpu, serve_exe)
    try:
        os.makedirs(os.path.dirname(os.path.abspath(batch.summary_path)), exist_ok=True)
    except OSError as e:
        print(f"[swg-batch run] FAIL (input): cannot create the --summary directory: {e}", file=sys.stderr)
        return EXIT_USAGE
    try:
        doc = batch.execute()
    except KeyboardInterrupt:
        # serialise with the worker threads' record() calls (RLock: this thread may itself hold it)
        if batch.lock.acquire(timeout=30):
            try:
                batch.write_summary(final=False)
            finally:
                batch.lock.release()
        raise
    tag = "PASS" if doc["failed"] == 0 and doc["skipped"] == 0 and doc["passed"] == doc["total"] else "FAIL"
    modes = {}
    for r in doc["cases"]:
        modes[r["mode_used"]] = modes.get(r["mode_used"], 0) + 1
    print(f"[swg-batch run] {tag}: total={doc['total']} passed={doc['passed']} failed={doc['failed']} "
          f"skipped={doc['skipped']} resumed={doc['resumed']} modes={modes} wall_s={doc['wall_s']:.3f} "
          f"summary={batch.summary_path}", file=sys.stderr)
    return EXIT_OK if tag == "PASS" else EXIT_FAIL


def cmd_compare(a):
    try:
        rep = compare_trees(a.ref, a.test, a.files or None, a.allow_ref_extra_vars, a.allow_ref_extra_files)
        if a.json:
            atomic_write_json(a.json, rep)
    except (BatchError, OSError) as e:
        print(f"[swg-batch compare] FAIL: {e}", file=sys.stderr)
        return EXIT_USAGE
    print(f"[swg-batch compare] {rep['verdict']}: files={rep['files_compared']} words={rep['words_compared']} "
          f"bit_diffs={rep['bit_diffs']}", file=sys.stderr)
    return EXIT_OK if rep["verdict"] == "PASS" else EXIT_FAIL


def cmd_selftest(_a):
    pkg = os.path.dirname(os.path.abspath(__file__))
    suite = unittest.defaultTestLoader.discover(start_dir=pkg, pattern="test_*.py", top_level_dir=os.path.dirname(pkg))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.wasSuccessful() and result.testsRun > 0:
        print(f"[swg-batch selftest] PASS ({result.testsRun} tests)")
        return EXIT_OK
    print("[swg-batch selftest] FAIL", file=sys.stderr)
    return EXIT_FAIL


def build_parser():
    p = argparse.ArgumentParser(prog="swg-batch", description=(
        "SWAN_GPU drop-in swanrun and multi-sea-state batch runner (stationary decks; serve groups through "
        "swg-serve, everything else through a bounded swangpu worker pool; fail closed)."))
    p.add_argument("--version", action="version", version=f"swg-batch {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("swanrun", help="drop-in SWAN swanrun: <casename>.swn -> INPUT -> swangpu -> .prt/.erf")
    s.add_argument("-input", "--input", required=True, metavar="CASENAME", help="case name (<casename>.swn)")
    s.add_argument("--swangpu", default=_default_swangpu(), help="hosted SWAN_GPU binary (default $SWG_SWANGPU or PATH)")
    s.add_argument("--workdir", default=".", help="directory holding <casename>.swn (default: .)")
    s.add_argument("--backend", choices=("cuda", "cpu"), help="SWG_BACKEND (honoured by validation builds only)")
    s.add_argument("--fallback", choices=("cpu", "none"), help="SWG_FALLBACK (none = fail closed with status -4)")
    s.add_argument("--timeout", type=_timeout, help="kill the run after this many seconds (exit 3)")
    s.add_argument("--keep-input", action="store_true", help="leave the staged INPUT in place")
    s.add_argument("--force", action="store_true", help="set aside an unrelated INPUT and restore it afterwards")
    s.add_argument("--json-receipt", metavar="PATH", help="write a strict JSON receipt of the run")
    s.add_argument("--quiet", action="store_true", help="capture SWAN's console in <casename>.swg-console.log")
    s.set_defaults(func=cmd_swanrun)

    r = sub.add_parser("run", help="run many stationary cases (case dirs / manifest / template x matrix)")
    src = r.add_mutually_exclusive_group(required=True)
    src.add_argument("--cases-dir", help="directory whose sub-directories hold INPUT or one *.swn each")
    src.add_argument("--cases-glob", help="glob of case directories (quote it)")
    src.add_argument("--manifest", help="cases.json / cases.csv with id, dir, [input]")
    src.add_argument("--template", help="base .swn with {{VAR}} placeholders (needs --matrix)")
    r.add_argument("--matrix", help="states.csv / states.json: column id + one column per template variable")
    r.add_argument("--files-dir", help="where template input files live (default: the template's directory)")
    r.add_argument("--out-dir", required=True, help="batch output directory (one sub-directory per case)")
    r.add_argument("--mode", choices=("auto", "serve", "cli"), default="auto",
                   help="auto: serve compatible groups, cli otherwise; serve: refuse anything not servable")
    r.add_argument("--jobs", type=_pos_int, default=1, help="concurrent swangpu workers (default 1: one GPU solve)")
    r.add_argument("--swangpu", default=_default_swangpu(), help="hosted SWAN_GPU binary")
    r.add_argument("--swg-serve", help="swg-serve binary (default $SWG_SERVE, <build>/swg-serve next to swangpu, PATH)")
    r.add_argument("--backend", choices=("cuda", "cpu"), help="SWG_BACKEND for swangpu / --backend of swg-serve")
    r.add_argument("--fallback", choices=("cpu", "none"), help="SWG_FALLBACK of the swangpu runs")
    r.add_argument("--timeout", type=_timeout, help="per-case timeout in seconds (served hours: per hour)")
    r.add_argument("--serve-chunk", type=_pos_int, default=256, help="hours per run_stage21 request (<= 1024)")
    r.add_argument("--summary", help="summary path (default <out-dir>/batch_summary.json)")
    r.add_argument("--dry-run", action="store_true", help="print the validated plan / grouping JSON, run nothing")
    r.add_argument("--resume", action="store_true", help="skip cases whose passed receipt and outputs still verify")
    r.add_argument("--fail-fast", action="store_true", help="stop scheduling after the first failed case")
    r.add_argument("--keep-capsules", action="store_true", help="keep the serve anchor capsules")
    r.set_defaults(func=cmd_run)

    c = sub.add_parser("compare", help="bitwise comparison of SWAN output files of two directories")
    c.add_argument("ref")
    c.add_argument("test")
    c.add_argument("--files", nargs="+", help=("file names to compare (default: every *.mat; the two *.mat file sets "
                                                "must be equal)"))
    c.add_argument("--allow-ref-extra-files", action="store_true",
                   help="*.mat files present only in REF are not a failure (default sets only)")
    c.add_argument("--allow-ref-extra-vars", action="store_true",
                   help="MAT variables present only in REF (e.g. XP/YP of a full deck) are not a failure")
    c.add_argument("--json", help="write the comparison report")
    c.set_defaults(func=cmd_compare)

    t = sub.add_parser("selftest", help="run the unit tests")
    t.set_defaults(func=cmd_selftest)
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    try:
        return a.func(a)
    except BatchError as e:
        print(f"[swg-batch] FAIL ({e.kind}): {e}", file=sys.stderr)
        return EXIT_USAGE


if __name__ == "__main__":
    sys.exit(main())
