#!/usr/bin/env bash
# Pre-registered gate of lane m1b-m1pos-integrate (M1-POS + M1-POS+ Integration Sprint).
# Usage:
#   scripts/gate_m1pos.sh [--out DIR] [--detached] [--fresh] [--keep] [--skip step,...]
# Default --out: $SWG_DATA/m1b-m1pos-integrate
# With --detached, creates a clean detached git worktree at HEAD under <out>/wt, runs the gate
# there (recording dirty=False on the committed SHA), and deletes <out>/wt on exit unless --keep.
set -euo pipefail
export LC_ALL=C
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/scripts/host.sh"

DETACHED=0
KEEP=0
OUT="${SWG_DATA}/m1b-m1pos-integrate"
PASS_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --detached) DETACHED=1; shift ;;
    --keep) KEEP=1; PASS_ARGS+=("$1"); shift ;;
    --out) OUT="$2"; PASS_ARGS+=("$1" "$2"); shift 2 ;;
    *) PASS_ARGS+=("$1"); shift ;;
  esac
done

mkdir -p "$OUT"
if [[ "$DETACHED" == 1 ]]; then
  WT="$OUT/wt"
  if [[ -d "$WT" ]]; then
    git -C "$ROOT" worktree remove --force "$WT" >/dev/null 2>&1 || true
    rm -rf -- "$WT"
  fi
  git -C "$ROOT" worktree prune >/dev/null 2>&1 || true
  SHA="$(git -C "$ROOT" rev-parse HEAD)"
  git -C "$ROOT" worktree add --detach "$WT" "$SHA" >/dev/null
  # Symlink pristine external/ (verified against oracle/SHA256SUMS inside gate_m1pos.py)
  EXT_SRC="${SWG_EXTERNAL:-$ROOT/external}"
  if [[ ! -d "$EXT_SRC/swan4151" && -d "$HOME/src/swan_gpu/external/swan4151" ]]; then
    EXT_SRC="$HOME/src/swan_gpu/external"
  fi
  ln -s "$EXT_SRC" "$WT/external"
  cleanup_wt() {
    if [[ "$KEEP" == 0 ]]; then
      git -C "$ROOT" worktree remove --force "$WT" >/dev/null 2>&1 || true
      rm -rf -- "$WT"
      git -C "$ROOT" worktree prune >/dev/null 2>&1 || true
    fi
  }
  trap cleanup_wt EXIT
  python3 -I "$WT/tests/m1pos/gate_m1pos.py" --root "$WT" --out "$OUT" "${PASS_ARGS[@]}"
else
  python3 -I "$ROOT/tests/m1pos/gate_m1pos.py" --root "$ROOT" --out "$OUT" "${PASS_ARGS[@]}"
fi
