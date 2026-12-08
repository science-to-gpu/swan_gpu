#!/usr/bin/env bash
# Twin runs for the calibration report: every suite case on the pristine twins o0 (-O0), fma (fused multiply-add)
# and ref64 (REAL*8) for the outputs and on o0i / fmai / inst64 (same flags + savepoint patches) for the state after
# every iteration; ref0 (the manager's -O0 -fcheck=all twin) is run too and its status recorded (it aborts in
# SWAN's input reading).
# Usage: oracle/tools/twin_suite.sh [case …]      runs -> $SWG_TWIN_ROOT (default $SWG_DATA/m0-oracle/runs/twin)
# Existing ok runs of the same executable are kept (delete a run directory by hand to redo it).
set -uo pipefail
export LC_ALL=C
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
source "$ROOT/scripts/host.sh"
PY="${SWG_PY:-python3}"
export SWG_RUN_ROOT="${SWG_TWIN_ROOT:-$SWG_DATA/m0-oracle/runs/twin}"
export SWG_TIMEOUT="${SWG_TIMEOUT:-7200}"
mkdir -p "$SWG_RUN_ROOT"
if [[ $# -gt 0 ]]; then CASES=("$@"); else mapfile -t CASES < <("$PY" "$ROOT/oracle/tools/caseman.py" list); fi
for v in ref64 inst64 o0 o0i fma fmai ref0; do
  todo=()
  for c in "${CASES[@]}"; do [[ -f "$SWG_RUN_ROOT/$c-$v/run.json" ]] || todo+=("$c"); done
  [[ ${#todo[@]} -gt 0 ]] || continue
  if [[ "$v" == inst* || "$v" == o0i || "$v" == fmai ]]; then
    SWG_SP_FILE=sp.swgsp SWG_SP_ITERSTATE=all SWG_SP_VISIT=all "$ROOT/oracle/tools/run_batch.sh" "$v" "${todo[@]}"
  else
    env -u SWG_SP_FILE "$ROOT/oracle/tools/run_batch.sh" "$v" "${todo[@]}"
  fi
done
echo "[twin_suite] done"
