#!/usr/bin/env bash
# Oracle fixtures of lane m1a-transport: every deck on the instrumented oracle (`inst`) with
#   - the full state after EVERY sweep of every iteration (V2 lockstep),
#   - point-phase records of every 53rd visit (offset 7) in iterations 1-2 (V0/V1 point replay),
#   - visitation order and iteration log.
# The inst run must reproduce the serial outputs byte for byte (checked here, PRINT rule line 3).
# Usage: tests/m1a/mkfixtures.sh [case ...]      output: $SWG_M1A_ROOT/fixtures/<case>/  (never in git)
set -euo pipefail
export LC_ALL=C
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
source "$ROOT/scripts/host.sh"
G="${SWG_M1A_ROOT:-$SWG_DATA/m1a-transport}"
CASES=("$@"); [[ ${#CASES[@]} -gt 0 ]] || CASES=(m1a_refrac m1a_harin_sordup m1a_harin_bsbt m1a_harin_rot m1a_nonstat2)
[[ -x "$ROOT/oracle/build/inst/swan.exe" && -x "$ROOT/oracle/build/serial/swan.exe" ]] || { echo "build oracles first (scripts/build_oracle.sh serial|inst)" >&2; exit 2; }
mkdir -p "$G/fixtures" "$G/runs"
for c in "${CASES[@]}"; do
  fx="$G/fixtures/$c"; ser="$G/runs/$c-serial"
  [[ -f "$ser/run.json" ]] || SWG_RUN_ROOT="$G/runs" "$ROOT/scripts/run_case.sh" "$c" serial
  if [[ -d "$fx" ]]; then find "$fx" -maxdepth 1 -type f -delete; rmdir "$fx"; fi
  SWG_SP_FILE=sp.swgsp SWG_SP_SWEEPSTATE=all SWG_SP_ITERSTATE=all SWG_SP_VISIT=all SWG_SP_EVERY=53,7 SWG_SP_PT_ITERS=1:2 SWG_SP_PT_SWEEPS=all \
    "$ROOT/scripts/run_case.sh" "$c" inst "$fx"
  # parity of this very run: every output of the instrumented run equals the serial run
  n=0
  for f in "$ser"/*; do
    b="$(basename "$f")"
    case "$b" in run.json|console.log|swaninit|norm_end|Errfile|INPUT) continue;; esac
    [[ -f "$fx/$b" ]] || { echo "[mkfixtures] $c: $b missing in inst run" >&2; exit 1; }
    if [[ "$b" == PRINT ]]; then
      cmp -s <(sed 3d "$f") <(sed 3d "$fx/$b") || { echo "[mkfixtures] $c: PRINT differs" >&2; exit 1; }
    else
      cmp -s "$f" "$fx/$b" || { echo "[mkfixtures] $c: $b differs from serial" >&2; exit 1; }
    fi
    n=$((n+1))
  done
  sha256sum "$fx/sp.swgsp" | cut -d' ' -f1 > "$fx/sp.swgsp.sha256"
  echo "[mkfixtures] $c: parity $n files identical to serial; savepoints $(stat -c %s "$fx/sp.swgsp") bytes"
done
