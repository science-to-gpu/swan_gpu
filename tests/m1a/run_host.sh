#!/usr/bin/env bash
# Run one suite case with a hosted SWAN executable (swangpu) in a fresh directory.
# Usage: tests/m1a/run_host.sh <exe> <case> <outdir>     (outdir under $SWG_DATA or /tmp/swg_*; re-created)
# Environment is passed through (SWG_BACKEND, SWG_FALLBACK, SWG_CAPSULE, SWG_CAPSULE_MAX, SWG_M1A_*).
# Prints nothing on success; exit 1 when SWAN did not end normally.
set -euo pipefail
export LC_ALL=C
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
source "$ROOT/scripts/host.sh"   # $SWG_DATA, $SWG_CPUS, python3 + numpy of the toolchain
EXE="$(readlink -f "$1")"; CASE="$2"; OUT="$3"
PY="${SWG_PY:-python3}"
[[ -x "$EXE" ]] || { echo "missing exe $EXE" >&2; exit 2; }
case "$OUT" in "$SWG_DATA"/*|/tmp/swg_*) ;; *) echo "outdir must be under $SWG_DATA or /tmp/swg_*" >&2; exit 2 ;; esac
if [[ -d "$OUT" ]]; then find "$OUT" -maxdepth 1 -type f -delete; rmdir "$OUT"; fi
"$PY" "$ROOT/oracle/tools/caseman.py" stage "$CASE" "$OUT"
TMO="${SWG_TIMEOUT:-$("$PY" "$ROOT/oracle/tools/caseman.py" get "$CASE" timeout_s)}"
rc=0
( cd "$OUT" && ulimit -c 0 && nice -n 19 taskset -c "$SWG_CPUS" timeout "$TMO" "$EXE" > console.log 2> stderr.txt ) || rc=$?
[[ $rc == 0 && -f "$OUT/norm_end" ]] || { echo "$CASE: abnormal end (rc=$rc)" >&2; tail -5 "$OUT/PRINT" >&2 || true; tail -5 "$OUT/stderr.txt" >&2 || true; exit 1; }
