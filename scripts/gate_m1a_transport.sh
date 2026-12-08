#!/usr/bin/env bash
# Pre-registered gate of lane m1a-transport (dev-record). Builds everything from this
# checkout, regenerates oracle fixtures and capsules, and writes <out>/gate.json (+ timing_m1a_transport.json).
# Exit 0 only if every check passes, all seven mutants are killed, nothing was skipped and the tree is clean.
# Usage: scripts/gate_m1a_transport.sh [--out DIR] [--skip step,...] [--keep]   (default out: $SWG_DATA/m1a-transport)
# Host settings (data dir, CPUs, GPU architecture, toolchain) come from scripts/host.sh. GPU work goes through
# scripts/gpu_run.sh; CPU work is niced and pinned to $SWG_CPUS.
set -euo pipefail
export LC_ALL=C
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/scripts/host.sh"
exec python3 -I "$ROOT/tests/m1a/gate_m1a.py" --root "$ROOT" "$@"
