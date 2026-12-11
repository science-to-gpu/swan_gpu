#!/usr/bin/env bash
# Serialize GPU use on the one shared GPU of this host. Usage: gpu_run.sh --label <lane> [--timeout S] [--wait S] -- <cmd> [args...]
# Delegates to the host's machine-wide lock wrapper ($SWG_GPU_LOCK_CMD from scripts/host.sh: FIFO queue,
# holder file, shared with the other projects); falls back to a plain flock on the same lock file ($SWG_GPU_LOCK_FILE,
# default /tmp/swan_gpu.lock: the file the host lock wrapper flocks).
#
# External lock (S5 / Pass-1 A4, L0395): a caller that ALREADY holds the machine GPU lock for its whole life (e.g. an
# external GPU scheduler/broker wrapper with --self-locking, or a step under an outer gpu_run.sh)
# must not take a nested lock (a nested flock on the held lock starves until timeout). It proves the hold, never claims it:
#   SWG_GPU_LOCK_EXTERNAL_PROOF=<lockfile>:<pid>   accepted ONLY when ALL hold, re-verified on every call:
#     <lockfile> == the configured lock file;  <pid> is this process or a live ANCESTOR (PPid chain of /proc);  <pid> has an
#     fd on <lockfile> whose open file description holds the FLOCK WRITE lock (/proc/<pid>/fdinfo "lock:" line, same inode);
#     and a non-blocking flock of <lockfile> is refused (the lock is really held).
#   Any failure -> refused, rc 2 (never a silent fallback to "no lock"). A stale or copied proof is useless to a process that
#   is not a descendant of the holder. The bare SWG_GPU_LOCK_EXTERNAL flag of the first draft is refused (rc 2).
#   gpu_run.sh --external-proof   prints <lockfile>:<pid> of the NEAREST ancestor that holds the lock (rc 2 if none).
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/host.sh"
LOCK="$(readlink -m "${SWG_GPU_LOCK_FILE:-/tmp/swan_gpu.lock}")"; LABEL="swan_gpu:$$"; TMO=1800; WAIT=7200

ppid_of() { awk '/^PPid:/{print $2}' "/proc/$1/status" 2>/dev/null; }
is_ancestor() {  # is_ancestor <pid>: <pid> is this process (a holder that exec'd gpu_run.sh keeps its lock fd) or an ancestor
  local p=$$
  while [[ -n "$p" && "$p" -gt 1 ]]; do [[ "$p" == "$1" ]] && return 0; p="$(ppid_of "$p")"; done
  return 1
}
holds_lock() {  # holds_lock <pid>: one fd of <pid> is <lockfile> and its open file description holds the FLOCK WRITE lock
  local fd ino want
  want="$(stat -L -c %i "$LOCK" 2>/dev/null)" || return 1
  for fd in /proc/"$1"/fd/*; do
    [[ "$(readlink "$fd" 2>/dev/null)" == "$LOCK" ]] || continue
    ino="$(awk '/^ino:/{print $2}' "/proc/$1/fdinfo/${fd##*/}" 2>/dev/null)"
    [[ "$ino" == "$want" ]] || continue
    grep -Eq "^lock:[[:space:]]+[0-9]+: FLOCK +ADVISORY +WRITE .*:${want} " "/proc/$1/fdinfo/${fd##*/}" 2>/dev/null && return 0
  done
  return 1
}
lock_busy() {  # rc 0 = someone holds the lock (a non-blocking flock from a fresh open file description conflicts)
  local r=0
  [[ -e "$LOCK" ]] || return 1
  flock -n -E 75 "$LOCK" true 2>/dev/null || r=$?
  [[ "$r" == 75 ]]
}
verify_proof() {  # verify_proof <lockfile>:<pid> -> 0 or prints why
  local f="${1%:*}" pid="${1##*:}"
  [[ "$1" == *:* && "$pid" =~ ^[1-9][0-9]*$ ]] || { echo "malformed (want <lockfile>:<pid>)"; return 1; }
  [[ "$(readlink -m "$f")" == "$LOCK" ]] || { echo "lock file $f is not the configured $LOCK"; return 1; }
  is_ancestor "$pid" || { echo "pid $pid is neither this process nor an ancestor of it"; return 1; }
  lock_busy || { echo "$LOCK is not held by anyone"; return 1; }
  holds_lock "$pid" || { echo "pid $pid does not hold the flock on $LOCK"; return 1; }
  return 0
}

if [[ "${1:-}" == --external-proof ]]; then  # nearest ancestor that holds the lock
  lock_busy || { echo "[gpu_run] --external-proof: $LOCK is not held" >&2; exit 2; }
  p="$(ppid_of $$)"
  while [[ -n "$p" && "$p" -gt 1 ]]; do
    if holds_lock "$p"; then echo "$LOCK:$p"; exit 0; fi
    p="$(ppid_of "$p")"
  done
  echo "[gpu_run] --external-proof: no ancestor of pid $$ holds $LOCK" >&2; exit 2
fi
while [[ $# -gt 0 ]]; do case "$1" in
  --label) LABEL="swan_gpu:$2"; shift 2;; --timeout) TMO="$2"; shift 2;; --wait) WAIT="$2"; shift 2;;
  --) shift; break;; *) echo "usage: gpu_run.sh --label L [--timeout S] [--wait S] -- cmd | gpu_run.sh --external-proof" >&2; exit 2;; esac; done
[[ $# -gt 0 ]] || { echo "no command" >&2; exit 2; }
if [[ -n "${SWG_GPU_LOCK_EXTERNAL+x}" ]]; then
  echo "[gpu_run] refused: bare SWG_GPU_LOCK_EXTERNAL is not a lock proof (A4); use SWG_GPU_LOCK_EXTERNAL_PROOF=<lockfile>:<pid>" >&2; exit 2
fi
if [[ -n "${SWG_GPU_LOCK_EXTERNAL_PROOF+x}" ]]; then
  why="$(verify_proof "$SWG_GPU_LOCK_EXTERNAL_PROOF")" || {
    echo "[gpu_run] refused: external lock proof '$SWG_GPU_LOCK_EXTERNAL_PROOF': $why" >&2; exit 2; }
  echo "[gpu_run] $LABEL: GPU lock $LOCK held by ancestor pid ${SWG_GPU_LOCK_EXTERNAL_PROOF##*:} (verified): no nested lock" >&2
  exec env SWG_GPU_LOCK_HELD=1 timeout "$TMO" "$@"
fi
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
