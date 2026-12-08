#!/usr/bin/env bash
# Parity proof over the suite: oracle/tools/parity_suite.sh [variant=inst] [case …]   (default: all cases)
# One pinned core per job (SWG_CORES, default: the CPUs of $SWG_CPUS, scripts/host.sh).  Proofs -> tests/oracle/parity/ or $SWG_PARITY_OUT.
set -uo pipefail
export LC_ALL=C
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
POOL="${SWG_CORES:-}"
source "$ROOT/scripts/host.sh"
PY="${SWG_PY:-python3}"
V="${1:-inst}"; shift || true
if [[ $# -gt 0 ]]; then CASES=("$@"); else mapfile -t CASES < <("$PY" "$ROOT/oracle/tools/caseman.py" list); fi
read -r -a CORES <<< "${POOL:-${SWG_CPUS//,/ }}"
OUTDIR="${SWG_PARITY_OUT:-$ROOT/tests/oracle/parity}"
export ROOT PY V OUTDIR
printf '%s\n' "${CASES[@]}" | xargs -P "${#CORES[@]}" --process-slot-var=SWG_SLOT -I{} bash -c '
  cores=('"${CORES[*]}"'); export SWG_CPUS="${cores[$SWG_SLOT]}"
  sfx=""; [[ "$V" == inst ]] || sfx=".$V"
  "$PY" "$ROOT/oracle/tools/parity.py" "{}" --variant "$V" --out "$OUTDIR/{}$sfx.json" || echo "[parity_suite] NOT PASS: {} $V"'
