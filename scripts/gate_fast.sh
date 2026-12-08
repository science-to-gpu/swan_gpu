#!/usr/bin/env bash
# Manager's merge gate: runs every lane gate listed in scripts/gates.fast on THIS checkout (the merged
# tree) and fails on the first red one. Usage: scripts/gate_fast.sh [--out DIR]
set -euo pipefail
export LC_ALL=C
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; source "$ROOT/scripts/host.sh"; OUT="$SWG_DATA/merge-gate/$(git -C "$ROOT" rev-parse --short HEAD)-$(date -u +%H%M%S)"
[[ "${1:-}" == --out ]] && OUT="$2"
mkdir -p "$OUT"; rc=0
while read -r gate; do
  [[ -z "$gate" || "$gate" == \#* ]] && continue
  name="$(basename "$gate" .sh)"; mkdir -p "$OUT/$name"
  if "$ROOT/$gate" --out "$OUT/$name" > "$OUT/$name.log" 2>&1; then echo "PASS $gate"; else echo "FAIL $gate (log $OUT/$name.log)"; rc=1; break; fi
done < "$ROOT/scripts/gates.fast"
echo "merge gate rc=$rc out=$OUT"; exit $rc
