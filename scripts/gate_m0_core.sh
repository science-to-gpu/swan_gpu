#!/usr/bin/env bash
# Pre-registered gate of lane m0-core (dev-record). Builds everything from this checkout
# and writes $SWG_DATA/m0-core/gate.json (+ timing.json). Exit 0 only if every check passes.
# Usage: scripts/gate_m0_core.sh [--out DIR]     GPU work goes through scripts/gpu_run.sh.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/scripts/host.sh"
exec python3 -I "$ROOT/tests/core/gate_m0_core.py" --root "$ROOT" "$@"
