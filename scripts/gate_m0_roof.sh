#!/usr/bin/env bash
# Pre-registered gate of lane m0-roof (dev-record, ADR-0003): card constants reproduced in two
# GPU lock holds, counts regenerated from fresh capsules, the bound T_opt checked against every wall time
# measured on this host, mutants, portability grep, disk check. Builds everything from this checkout and
# writes $SWG_DATA/m0-roof/gate.json. Exit 0 only if every check passes.
# Usage: scripts/gate_m0_roof.sh [--out DIR]     GPU work goes through scripts/gpu_run.sh.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/scripts/host.sh"
export LC_ALL=C
exec python3 -I "$ROOT/tools/roof/gate.py" --root "$ROOT" "$@"
