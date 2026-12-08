#!/usr/bin/env bash
# Pre-registered gate for lane m1a-tmpl (ADR-0006 §§1, 3, 4 + ADR-0002 §5 rows 9 & 13).
# Usage:
#   scripts/gate_m1a_tmpl.sh --fast [--out DIR]      # <= 3 min author gate (incremental, no paired timing)
#   scripts/gate_m1a_tmpl.sh [--out DIR]             # full clean-checkout merge gate + paired non-regression timing
set -euo pipefail
export LC_ALL=C
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/scripts/host.sh"

exec python3 -I "$ROOT/tests/tmpl/gate_m1a_tmpl.py" --root "$ROOT" "$@"
