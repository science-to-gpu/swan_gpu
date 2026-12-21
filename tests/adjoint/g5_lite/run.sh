#!/usr/bin/env bash
# Reproducible CPU-only driver for ADR-0009 §5.2 prospective blind G5-lite recovery.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
source "$ROOT/scripts/host.sh"

LANE="$SWG_DATA/diff-g5-lite"
BUILD="$LANE/build/strict"
G5_DIR="$ROOT/tests/adjoint/g5_lite"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$LANE/logs" "$LANE/receipts"

cpu() { nice -n 19 taskset -c "$SWG_CPUS" "$@"; }
py() { cpu timeout 7200 python3 -I -B "$@"; }

do_build() {
  cpu cmake -G Ninja -S "$ROOT" -B "$BUILD" \
    -DCMAKE_BUILD_TYPE=Release \
    -DSWG_CUDA=OFF \
    -DSWG_BUILD_HOST=ON \
    -DSWG_PRESET_NAME=g5-strict-cpu \
    -DCMAKE_PROJECT_swan_gpu_INCLUDE="$G5_DIR/g5_lite.cmake"
  cpu timeout 600 cmake --build "$BUILD" --target g5_eval swangpu -j 4
}

case "${1:-all}" in
  build) do_build ;;
  seal) py "$G5_DIR/seal_targets.py" "${@:2}" ;;
  run) py "$G5_DIR/run_inversion.py" ;;
  verify) py "$G5_DIR/verify_cold.py" ;;
  test) py "$G5_DIR/test_verifier_mutants.py" ;;
  all)
    do_build
    py "$G5_DIR/seal_targets.py"
    py "$G5_DIR/run_inversion.py"
    py "$G5_DIR/test_verifier_mutants.py"
    py "$G5_DIR/verify_cold.py"
    ;;
  *) echo "Usage: bash $0 build|seal|run|verify|test|all" >&2; exit 2 ;;
esac
