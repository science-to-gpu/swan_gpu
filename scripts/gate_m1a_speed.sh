#!/usr/bin/env bash
# Pre-registered gate for lane m1a-speed (B1-B4 debt closure, SMEM latency tile, hot-loop opts,
# single-owner device INSAC/SWSTPC, conditional A/B split, matched §4.5 selection & roofline witness).
# Usage:
#   scripts/gate_m1a_speed.sh --fast [--out DIR]               # incremental author gate (~3-4 min)
#   scripts/gate_m1a_speed.sh [--out DIR] [--control-rev REV]  # full clean-checkout merge gate
set -euo pipefail
export LC_ALL=C
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/scripts/host.sh"

exec python3 -I "$ROOT/tests/perf/gate_m1a_speed.py" --root "$ROOT" "$@"
