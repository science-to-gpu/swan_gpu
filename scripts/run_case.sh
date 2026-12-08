#!/usr/bin/env bash
# Run one suite case on one oracle variant in a fresh directory and record what happened.
# Usage: scripts/run_case.sh <case> <variant> [outdir]
#   variant = a directory under oracle/build/ holding swan.exe (serial, ref0, ref64, inst, inst0, inst64, audit, …)
#   outdir  = fresh/empty directory (default $SWG_RUN_ROOT/<case>-<variant>, SWG_RUN_ROOT=$SWG_DATA/m0-oracle/runs)
# Environment: SWG_SP_* (savepoint selection, see oracle/tools/swgsp.ftn90) and SWG_AUDIT_* are passed through
#   and recorded in run.json.  SWG_CPUS (default: scripts/host.sh) is the taskset mask; runs are nice 19 and under `timeout`.
# Exit 0 only when SWAN ended normally (norm_end, no severe error) and the bit-preserving outputs exist.
set -euo pipefail
export LC_ALL=C   # a de_DE locale would make awk/printf print decimal commas
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/scripts/host.sh"   # $SWG_DATA, $SWG_CPUS, python3 + numpy of the toolchain
[[ $# -ge 2 ]] || { sed -n 2,9p "$0" >&2; exit 2; }
CASE="$1"; V="$2"
RUN_ROOT="${SWG_RUN_ROOT:-$SWG_DATA/m0-oracle/runs}"
OUT="${3:-$RUN_ROOT/$CASE-$V}"
PY="${SWG_PY:-python3}"
EXE="$ROOT/oracle/build/$V/swan.exe"
[[ -x "$EXE" ]] || { echo "[run_case] no executable for variant '$V' ($EXE); build it first" >&2; exit 2; }
[[ -f "$ROOT/tests/cases/$CASE/case.json" ]] || { echo "[run_case] unknown case '$CASE'" >&2; exit 2; }
CM="$ROOT/oracle/tools/caseman.py"
"$PY" "$CM" stage "$CASE" "$OUT"
TMO="${SWG_TIMEOUT:-$("$PY" "$CM" get "$CASE" timeout_s)}"
cd "$OUT"
t0=$(date +%s.%N); rc=0
ulimit -c 0   # a crashing variant (run-time checks, FPE traps) must not fill / with core dumps
timeout "$TMO" nice -n 19 taskset -c "$SWG_CPUS" "$EXE" > console.log 2>&1 || rc=$?
t1=$(date +%s.%N)
wall=$(echo "$t1 $t0" | awk '{printf "%.3f", $1-$2}')
"$PY" "$CM" record "$CASE" "$V" "$OUT" "$wall" "$rc"
