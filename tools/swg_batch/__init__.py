"""swg_batch -- drop-in `swanrun` wrapper and multi-sea-state batch runner for SWAN_GPU.

Pure Python 3 standard library.  Entry points:

  python3 -I -B tools/swg-batch {swanrun,run,compare,selftest} ...
  PYTHONPATH=tools python3 -B -m swg_batch {swanrun,run,compare,selftest} ...

`swanrun` runs one `<casename>.swn` deck through the hosted SWAN_GPU binary (`swangpu`) with SWAN's own
`swanrun` ergonomics (`INPUT` staging, `PRINT` -> `<casename>.prt`, `Errfile` -> `<casename>.erf`) and fails closed
on every outcome that is not a verified normal end.  `run` executes 1..N stationary cases (case directories, a
manifest, or a `{{VAR}}` template expanded over a sea-state matrix) either through a bounded `swangpu` worker pool
(`cli`) or, for groups that satisfy the exact `swg-serve` Stage-21 batch contract, through ONE persistent `swg-serve`
process (`serve`), and writes a strict `batch_summary.json`.  `compare` checks two output trees bit for bit.
"""

__version__ = "1.1.0"
SUMMARY_FORMAT = "swg-batch-summary/1"
CASE_RECEIPT_FORMAT = "swg-batch-case/2"  # /2 binds effective backend/fallback, swg-serve hash, --mode
SWANRUN_RECEIPT_FORMAT = "swg-batch-swanrun/1"
