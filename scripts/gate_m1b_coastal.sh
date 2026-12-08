#!/usr/bin/env bash
# Pre-registered gate of lane m1b-coastal-core (dev-record "Full Validation Ladder"). Builds
# everything from this checkout, regenerates the serial runs, SWG_SP_SRCPHASE=1 fixtures and capsules of
# tests/cases/m1b_sbot + m1b_surf case by case (generate -> check -> delete; finished cases resume), and writes
# <out>/gate.json. Exit 0 only if every check passes, every applicable mutant is killed, nothing was skipped and the
# tree is clean.
# Usage: scripts/gate_m1b_coastal.sh [--out DIR] [--skip step,...] [--keep] [--fresh]  (default out: $SWG_DATA/m1b-coastal-core)
# Host settings (data dir, CPUs, GPU architecture, toolchain) come from scripts/host.sh. GPU work goes through
# scripts/gpu_run.sh; CPU work is niced and pinned to $SWG_CPUS.
set -euo pipefail
export LC_ALL=C
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/scripts/host.sh"
exec python3 -I "$ROOT/tests/m1b_coastal/gate_m1b_coastal.py" --root "$ROOT" "$@"
