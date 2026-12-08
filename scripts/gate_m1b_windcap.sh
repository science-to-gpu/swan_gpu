#!/usr/bin/env bash
# Pre-registered gate of lane m1b-wind-cap-sph (bundled M1b Sprint 2: spherical CCM/DSPHER + SWIND5/PRECOR +
# SWCAP IWCAP=7 + Q2/Q3 canaries). Builds the slice from this checkout, regenerates oracle fixtures and capsules case
# by case (generate -> check -> delete; finished cases resume from json/<case>.done.json unless --fresh) and writes
# <out>/gate.json (+ timing_m1b_windcap.json, ptxas_spills.json). Exit 0 only if every check passes, every mutant is
# killed, nothing was skipped and the tree is clean. Checks: tests/m1b_windcap/gate_windcap.py (docstring).
# Usage: scripts/gate_m1b_windcap.sh [--out DIR] [--skip step,...] [--fresh]   (default out: $SWG_DATA/m1b-wind-cap-sph)
# SWG_EXTERNAL: directory to link as external/ when the checkout has none (else scripts/fetch_swan.sh); the pins of
# oracle/SHA256SUMS are verified either way. Host settings come from scripts/host.sh; GPU work goes through scripts/gpu_run.sh; CPU work is niced and pinned.
set -euo pipefail
export LC_ALL=C
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/scripts/host.sh"
exec python3 -I "$ROOT/tests/m1b_windcap/gate_windcap.py" --root "$ROOT" "$@"
