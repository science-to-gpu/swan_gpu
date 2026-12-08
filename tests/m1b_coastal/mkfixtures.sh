#!/usr/bin/env bash
# Oracle fixtures of lane m1b-coastal-core (SBOT IBOT=1, SSURF/FRABRE ISURF=1, SWSNL2 IQUAD=2, limiter, RESCALE, SWSTPC):
#   - full state after EVERY sweep of every iteration (V2 lockstep, SWG_SP_SWEEPSTATE/ITERSTATE=all),
#   - point-phase records incl. the sub-source records (SWG_SP_SRCPHASE=1) of every 37th visit (offset 1)
#     in iterations 1-3 (m1b_sbot: 1-all) plus the m1b_surf EMAX beach tasks (V0 point replay),
#   - visitation order and iteration log.
# The inst run must reproduce the serial outputs byte for byte (checked here, PRINT rule line 3).
# Usage: tests/m1b_coastal/mkfixtures.sh [case ...]    output: $SWG_M1B_COASTAL_ROOT/fixtures/<case>/ (never in git)
set -euo pipefail
export LC_ALL=C
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
source "$ROOT/scripts/host.sh"
G="${SWG_M1B_COASTAL_ROOT:-$SWG_DATA/m1b-coastal-core}"
CASES=("$@"); [[ ${#CASES[@]} -gt 0 ]] || CASES=(m1b_sbot m1b_surf)
[[ -x "$ROOT/oracle/build/inst/swan.exe" && -x "$ROOT/oracle/build/serial/swan.exe" ]] || { echo "build oracles first (scripts/build_oracle.sh serial|inst)" >&2; exit 2; }
have="$(sha256sum "$ROOT/oracle/build/serial/swan.exe" | cut -d' ' -f1)"
[[ "$have" == bbd80445984023a905c26d6f2c684ad087bd3afe2ff33cab4f0aeef397c7302f ]] || { echo "[mkfixtures] serial pin mismatch: $have" >&2; exit 1; }
mkdir -p "$G/fixtures" "$G/runs"
for c in "${CASES[@]}"; do
  fx="$G/fixtures/$c"; ser="$G/runs/$c-serial"
  [[ -f "$ser/run.json" ]] || SWG_RUN_ROOT="$G/runs" "$ROOT/scripts/run_case.sh" "$c" serial
  if [[ -d "$fx" ]]; then find "$fx" -maxdepth 1 -type f -delete; rmdir "$fx"; fi
  extra=(); its="1:3"
  case "$c" in
    m1b_sbot) its="all" ;;
    m1b_surf) extra=(SWG_SP_POINTS="57,5;57,1;57,31") ;;
  esac
  env SWG_SP_FILE=sp.swgsp SWG_SP_SRCPHASE=1 SWG_SP_SWEEPSTATE=all SWG_SP_ITERSTATE=all SWG_SP_VISIT=all SWG_SP_EVERY=37,1 \
    SWG_SP_PT_ITERS="$its" SWG_SP_PT_SWEEPS=all "${extra[@]}" "$ROOT/scripts/run_case.sh" "$c" inst "$fx"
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
