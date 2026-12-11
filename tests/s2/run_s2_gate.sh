#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
source "$ROOT/scripts/host.sh"

LANE="${SWG_S2_LANE:-stage2-s2-structured}"
DATA_DIR="$SWG_DATA/$LANE"
CPU_BUILD="${SWG_S2_CPU_BUILD:-$DATA_DIR/build/cpu}"
CUDA_BUILD="${SWG_S2_CUDA_BUILD:-$DATA_DIR/build/cuda}"
SWANGPU="${SWG_S2_SWANGPU:-$CPU_BUILD/host/swangpu}"
ORACLE="${SWG_ORACLE_REF:-$SWG_ROOT_MAIN/oracle/build/serial/swan.exe}"
OUT_JSON="${SWG_S2_GATE_JSON:-$DATA_DIR/gate.json}"

mkdir -p "$DATA_DIR"
rm -f "$OUT_JSON"
exec nice -n 19 taskset -c "$SWG_CPUS" python3 -I -B "$ROOT/tests/s2/run_s2_gate.py" \
  --cpu-build "$CPU_BUILD" \
  --cuda-build "$CUDA_BUILD" \
  --swangpu "$SWANGPU" \
  --oracle "$ORACLE" \
  --out-json "$OUT_JSON" \
  "$@"
