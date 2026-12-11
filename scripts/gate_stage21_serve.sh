#!/usr/bin/env bash
# End-to-end Stage-21 persistent swg-serve gate (lane m2-stage21-serve).
# Emits $SWG_DATA/m2-stage21-serve/gate.json and prunes heavy scratch automatically on exit.
# Usage:
#   export SWG_CPUS="0,1,6,7"
#   scripts/gate_stage21_serve.sh [--keep-kit] [--build-cuda build/cuda]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/scripts/host.sh"

KEEP_KIT=0
BUILD_CUDA="$ROOT/build/cuda"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --keep-kit) KEEP_KIT=1; shift ;;
    --build-cuda) BUILD_CUDA="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

export LC_ALL=C
: "${SWG_CPUS:?SWG_CPUS must be exported from the lane contract}"
PIN=(nice -n 19 taskset -c "$SWG_CPUS")

OUT_DIR="$SWG_DATA/m2-stage21-serve"
KIT="$OUT_DIR/kit"
RES="$OUT_DIR/drive_result.json"
GATE="$OUT_DIR/gate.json"
mkdir -p "$OUT_DIR"
rm -f "$GATE" "$RES"

echo "[gate_stage21_serve] 1/3 staging Tenerife BOUNDSPEC (no_dissurf + with_dissurf) & BOUNDNEST1 refs on CPUs $SWG_CPUS ..."
"${PIN[@]}" python3 "$ROOT/tests/nest/gate_stage21_batch.py" stage --kit "$KIT" --build "$BUILD_CUDA"

echo "[gate_stage21_serve] 2/3 driving release/val/prod/mutant swg-serve + 16x swangpu CLI under GPU lock ..."
"$ROOT/scripts/gpu_run.sh" --label m2-stage21-serve -- \
  "${PIN[@]}" python3 "$ROOT/tests/nest/gate_stage21_batch.py" drive --kit "$KIT" --build "$BUILD_CUDA" --result "$RES"

echo "[gate_stage21_serve] 3/3 scoring bit-exact fidelity, release isolation, atomicity, mutants & speed ..."
RC=0
"${PIN[@]}" python3 "$ROOT/tests/nest/gate_stage21_batch.py" score --kit "$KIT" --build "$BUILD_CUDA" --result "$RES" --out "$GATE" || RC=$?

if [[ "$KEEP_KIT" -eq 0 ]]; then
  "${PIN[@]}" python3 "$ROOT/tests/nest/gate_stage21_batch.py" prune --kit "$KIT"
fi
echo "[gate_stage21_serve] gate JSON: $GATE (rc=$RC)"
exit "$RC"
