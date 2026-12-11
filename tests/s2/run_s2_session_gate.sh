#!/usr/bin/env bash
# Pre-registered gate of lane stage2-s2-session-glue (M-S2G). Usage: tests/s2/run_s2_session_gate.sh [--allow-dirty]
# Builds are expected in $SWG_DATA/<lane>/build/{cpu,cuda,cpu-asan} (tests/s2/run_s2_session_gate.py documents the steps).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
source "$ROOT/scripts/host.sh"
LANE=stage2-s2-session-glue
DATA_DIR="$SWG_DATA/$LANE"
OUT_JSON="${SWG_S2S_GATE_JSON:-$DATA_DIR/gate.json}"
WORK="$DATA_DIR/gate_work"
ORACLE="${SWG_ORACLE_REF:-$SWG_ROOT_MAIN/oracle/build/serial/swan.exe}"
CSAN="${SWG_COMPUTE_SANITIZER:-$(command -v compute-sanitizer || echo "$CUDA_HOME/bin/compute-sanitizer")}"
mkdir -p "$DATA_DIR" "$WORK"
rm -f "$OUT_JSON"
rc=0
nice -n 19 taskset -c "$SWG_CPUS" python3 -I -B "$ROOT/tests/s2/run_s2_session_gate.py" \
  --cpu-build "$DATA_DIR/build/cpu" --cuda-build "$DATA_DIR/build/cuda" --asan-build "$DATA_DIR/build/cpu-asan" \
  --oracle "$ORACLE" --gpu-run "$ROOT/scripts/gpu_run.sh" --compute-sanitizer "$CSAN" \
  --work "$WORK" --out-json "$OUT_JSON" "$@" || rc=$?
rmdir "$WORK" 2>/dev/null || true
exit "$rc"
