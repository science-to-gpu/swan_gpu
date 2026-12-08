#!/usr/bin/env bash
# Pre-registered gate of lane m1a-exec (dev-record). Builds everything from this checkout
# and writes $SWG_DATA/m1a-exec/gate.json (+ timing/*.json). Exit 0 only if every check passes.
# Usage: scripts/gate_m1a_exec.sh [--out DIR] [--resume]     GPU work goes through scripts/gpu_run.sh.
# Host settings (data directory, CPU set, GPU architecture, toolchain) come from scripts/host.sh;
# set the lane's CPU set first: export SWG_CPUS=…  (lane contract).
# Restart: an interrupted run (owner pause, crash) is continued with --resume from its last finished
# section or timing series; without it the gate starts from zero.
# Disk: the gate deletes its regenerable bulk (hosted run, capsule, trace dump) as it goes; what stays in
# DIR is gate.json, gate_state.json, timing/*.json and the small proof JSONs in gate_work/ (< 3 MB). The
# build directories (~400 MB) live in the checkout the gate runs in: run it from a detached worktree and
# remove that right after.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/scripts/host.sh"
exec python3 -I "$ROOT/tests/exec/gate_m1a_exec.py" --root "$ROOT" "$@"
