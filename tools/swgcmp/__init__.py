"""swgcmp -- the SWAN_GPU compare tool (comparison JSON per dev-record).

  python -m swgcmp compare REF CAND [--tol FILE] [--mode prod|strict] [--roi] [--only REGEX] [--case NAME] --out cmp.json
  python -m swgcmp selftest [--out FILE]
  python -m swgcmp twin census|replay|merge ...   (twin.py: frozen fixtures; the suite's twin pairs under the actual judge)
  python -m swgcmp twin --serial-root ...         (twin_calibrate.py: envelope report of scripts/gate_m0_oracle.sh)
  python -m swgcmp.mktables [--check]             (the PROPOSED swg-tolerance-2 tables + ratification manifest)

REF / CAND: a savepoint file (*.swgsp), a hotfile (*.hot), an output file (*.tab, *.tbl, *.mat, *.vts, *.vtu, spectral) or a
run directory of scripts/run_case.sh.  Parse the `verdict` field of the JSON; exit code 0 = PASS, 1 = FAIL.
"""
from .core import Field, Tolerances, ToleranceError, compare, measure, judge, array_field      # noqa: F401
from .loaders import load, load_file                                           # noqa: F401
from .api import compare_paths, load_tolerances                                # noqa: F401
