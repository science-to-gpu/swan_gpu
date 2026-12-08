#!/usr/bin/env bash
# Serialize GPU use on the one shared GPU of this host. Usage: gpu_run.sh --label <lane> [--timeout S] [--wait S] -- <cmd> [args...]
# Delegates to the host's machine-wide lock wrapper ($SWG_GPU_LOCK_CMD from scripts/host.sh: FIFO queue,
# holder file, shared with the other projects); falls back to a plain flock on the same lock file.
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/host.sh"
LOCK="${SWG_GPU_LOCK_FILE:-/tmp/swan_gpu.lock}"; LABEL="swan_gpu:$$"; TMO=1800; WAIT=7200
while [[ $# -gt 0 ]]; do case "$1" in
  --label) LABEL="swan_gpu:$2"; shift 2;; --timeout) TMO="$2"; shift 2;; --wait) WAIT="$2"; shift 2;;
  --) shift; break;; *) echo "usage: gpu_run.sh --label L [--timeout S] [--wait S] -- cmd" >&2; exit 2;; esac; done
[[ $# -gt 0 ]] || { echo "no command" >&2; exit 2; }
if [[ -x "$SWG_GPU_LOCK_CMD" ]]; then
  exec "$SWG_GPU_LOCK_CMD" --label "$LABEL" --lock-wait "$WAIT" -- env SWG_GPU_LOCK_HELD=1 timeout "$TMO" "$@"
fi
[[ -e "$LOCK" ]] || { touch "$LOCK" 2>/dev/null || true; chmod 666 "$LOCK" 2>/dev/null || true; }
exec 9>>"$LOCK"
flock -n 9 || { echo "[gpu_run] $LABEL waiting for GPU lock (max ${WAIT}s)…" >&2; flock -w "$WAIT" 9 || { echo "[gpu_run] lock timeout" >&2; exit 124; }; }
printf '%s pid=%s since=%s\n' "$LABEL" "$$" "$(date -u +%FT%TZ)" > "$LOCK.holder" 2>/dev/null || true
rc=0; SWG_GPU_LOCK_HELD=1 timeout "$TMO" "$@" 9>&- || rc=$?
: > "$LOCK.holder" 2>/dev/null || true
exit "$rc"
