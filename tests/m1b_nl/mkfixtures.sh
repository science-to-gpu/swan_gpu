#!/usr/bin/env bash
# Lane m1b-nl-triad oracle fixtures (never in git). For one suite case:
#   1. serial run (pinned exe bbd80445…), 2. inst run with SWG_SP_SRCPHASE=1 and the point selection given
#   in the environment (SWG_SP_*), 3. parity: every output of the inst run equals the serial run byte for byte
#   (PRINT minus line 3, the start-time line; FINDINGS S11), else exit 1.
# Usage: tests/m1b_nl/mkfixtures.sh <oracle_dir> <case> <outdir>
#   oracle_dir: output of tests/m1b_nl/build_oracles.sh (serial/swan.exe, inst/swan.exe)
#   selection env (defaults = V0 selection of this lane): SWG_SP_EVERY SWG_SP_PT_ITERS SWG_SP_PT_SWEEPS
# Writes <outdir>/serial/*, <outdir>/inst/{sp.swgsp,…}, <outdir>/parity.txt. Single-threaded, nice 19.
set -euo pipefail
export LC_ALL=C
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
source "$ROOT/scripts/host.sh"
ORA="${1:?oracle dir}"; CASE="${2:?case}"; OUT="${3:?outdir}"
case "$OUT" in "$SWG_DATA"/*) ;; *) echo "outdir must be under \$SWG_DATA" >&2; exit 2 ;; esac
PIN="$(grep '^exe_sha256: ' "$ROOT/cmake/oracle_pin.txt" | cut -d' ' -f2)"
[[ "$(sha256sum "$ORA/serial/swan.exe" | cut -d' ' -f1)" == "$PIN" ]] || { echo "serial exe is not the pin" >&2; exit 2; }
CPU1="${SWG_CPUS%%,*}"
TMO="$(python3 "$ROOT/oracle/tools/caseman.py" get "$CASE" timeout_s)"
if [[ -d "$OUT" ]]; then rm -rf -- "${OUT:?}/serial" "${OUT:?}/inst"; rm -f -- "$OUT/parity.txt"; fi
mkdir -p "$OUT"
run() {  # <exe> <dir> [env...]
  local exe="$1" dir="$2"; shift 2
  python3 "$ROOT/oracle/tools/caseman.py" stage "$CASE" "$dir" >/dev/null
  ( cd "$dir" && env "$@" nice -n 19 taskset -c "$CPU1" timeout "$TMO" "$exe" > console.log 2> stderr.txt )
  [[ -f "$dir/norm_end" ]] || { echo "$CASE: abnormal end in $dir" >&2; tail -3 "$dir/PRINT" >&2; exit 1; }
}
run "$ORA/serial/swan.exe" "$OUT/serial"
run "$ORA/inst/swan.exe" "$OUT/inst" SWG_SP_FILE=sp.swgsp SWG_SP_SRCPHASE=1 \
  SWG_SP_EVERY="${SWG_SP_EVERY:-11,1}" SWG_SP_PT_ITERS="${SWG_SP_PT_ITERS:-1:12}" SWG_SP_PT_SWEEPS="${SWG_SP_PT_SWEEPS:-all}" \
  SWG_SP_ITERSTATE="${SWG_SP_ITERSTATE:-all}" SWG_SP_VISIT="${SWG_SP_VISIT:-all}" ${SWG_SP_SWEEPSTATE:+SWG_SP_SWEEPSTATE=$SWG_SP_SWEEPSTATE}
n=0
for f in "$OUT"/serial/*; do
  b="$(basename "$f")"
  case "$b" in console.log|stderr.txt|swaninit|norm_end|Errfile|INPUT|.swg_staged) continue ;; esac
  [[ -f "$OUT/inst/$b" ]] || { echo "$CASE: $b missing in inst run" >&2; exit 1; }
  if [[ "$b" == PRINT ]]; then
    cmp -s <(sed 3d "$f") <(sed 3d "$OUT/inst/$b") || { echo "$CASE: PRINT differs" >&2; exit 1; }
  else
    cmp -s "$f" "$OUT/inst/$b" || { echo "$CASE: $b differs from serial" >&2; exit 1; }
  fi
  n=$((n+1))
done
sz=$(stat -c %s "$OUT/inst/sp.swgsp")
echo "case=$CASE parity_files=$n identical=1 serial_exe=$PIN inst_exe=$(sha256sum "$ORA/inst/swan.exe" | cut -d' ' -f1) sp_bytes=$sz sp_sha256=$(sha256sum "$OUT/inst/sp.swgsp" | cut -d' ' -f1)" | tee "$OUT/parity.txt"
