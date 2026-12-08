#!/usr/bin/env bash
# Run several suite cases on one variant, one pinned core per job.
# Usage: oracle/tools/run_batch.sh <variant> <case> [<case> …]
#   SWG_CORES (default: the CPUs of $SWG_CPUS, scripts/host.sh) = CPU pool, one job per CPU; the pool holds SMT
#   siblings: use SWG_CORES="${SWG_CPUS_TIMING//,/ }" for reference timings.  SWG_RUN_ROOT / SWG_SP_* / SWG_AUDIT_* pass through.
set -uo pipefail
export LC_ALL=C
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
V="$1"; shift
POOL="${SWG_CORES:-}"         # before host.sh: its SWG_CPUS default is the pool, a caller's SWG_CORES wins
source "$ROOT/scripts/host.sh"
read -r -a CORES <<< "${POOL:-${SWG_CPUS//,/ }}"
export ROOT V
printf '%s\n' "$@" | xargs -P "${#CORES[@]}" --process-slot-var=SWG_SLOT -I{} bash -c '
  cores=('"${CORES[*]}"'); export SWG_CPUS="${cores[$SWG_SLOT]}"
  "$ROOT/scripts/run_case.sh" "{}" "$V" || echo "[run_batch] FAILED {} $V" >&2'
