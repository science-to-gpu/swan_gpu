#!/usr/bin/env bash
# Pre-registered gate of lane m1b-admit-promote (dev-record): Sol #4 verified serial ADDDIS
# (LADDS=1) compositions admitted by m1pos_admissible + the first formal promotion of the 22 feature rows to
# gpu-validated for the STRICT profile (prod builds cap the rows at gpu-implemented; docs/measurements/M1_PROMOTE_DECISION.md).
# Usage: scripts/gate_m1b_admit_promote.sh [--out DIR] [--keep]
#   Creates a clean detached worktree of HEAD under <out>/wt (reused when at the same SHA: resumable), builds there
#   (-Werror presets: cuda full + CTest via scripts/gpu_run.sh, cpu full incl. the hosted swangpu + CTest, cpu-asan
#   m1pos_admit), builds the pinned serial oracle, runs tests/m1pos/audit_release.py and tests/m1pos/test_admit_promote.py
#   step by step (each step resumable on a sha-bound <step>.step_ok + rc 0 record + a sha-bound <step>.done), then writes <out>/gate.json (strict JSON, exact check census, dirty=false required).
#   The worktree is removed after a PASS (unless --keep); on FAIL it stays for resume. scripts/agent/disk_check.sh is
#   project-wide (other lanes) and is run by the author after the gate, not scored here.
# Fail-closed rules: a stale gate.json is deleted before any step and again before scoring; the scorer's exit status is
# checked; gate.json is written atomically and re-verified strictly (sha == HEAD, dirty is False, pass is True, every
# check ok is True). Run-scoped logs are replaced per attempt; a step with a non-zero rc never leaves a step_ok.
#   scripts/gate_m1b_admit_promote.sh --verdict-only <wt> <work> <out> <sha> <dirty> <serial>
#   runs only the verdict (used by test_admit_promote.py --selftest on synthetic dirs; no worktree, no steps).
set -euo pipefail
export LC_ALL=C
TAG="[admit-promote]"
verdict() {  # verdict <wt> <work> <out> <sha> <dirty> <serial>: 0 only for a fresh, strictly verified PASS
  local wt="$1" work="$2" out="$3" sha="$4" dirty="$5" serial="$6" src=0 vrc=0
  local py="$wt/tests/m1pos/test_admit_promote.py"
  rm -f -- "$out/gate.json"
  python3 -I "$py" --score --root "$wt" --work "$work" --out "$out" --sha "$sha" --dirty "$dirty" --serial "$serial" || src=$?
  python3 -I "$py" --verify-gate "$out/gate.json" --sha "$sha" || vrc=$?
  if [[ "$src" == 0 && "$vrc" == 0 ]]; then return 0; fi
  echo "$TAG verdict FAIL (scorer rc=$src, verify rc=$vrc)" >&2
  return 1
}
if [[ "${1:-}" == "--verdict-only" ]]; then
  [[ $# -eq 7 ]] || { echo "usage: $0 --verdict-only <wt> <work> <out> <sha> <dirty> <serial>" >&2; exit 2; }
  shift
  vr=0; verdict "$@" || vr=$?
  exit "$vr"
fi
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/scripts/host.sh"
OUT="$SWG_DATA/m1b-admit-promote/gate"
KEEP=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --out) OUT="$2"; shift 2 ;;
    --keep) KEEP=1; shift ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done
OUT="$(readlink -m "$OUT")"
case "$OUT" in "$(readlink -m "$SWG_DATA")"/*) ;; *) echo "$TAG --out must be below $SWG_DATA" >&2; exit 2 ;; esac
mkdir -p "$OUT"
rm -f -- "$OUT/gate.json"  # never keep a verdict of an earlier run
SHA="$(git -C "$ROOT" rev-parse HEAD)"
WT="$OUT/wt"
WORK="$OUT/work"
LOG="$OUT/gate.log"
if [[ -d "$WT" && "$(cat "$OUT/wt.sha" 2>/dev/null || true)" != "$SHA" ]]; then
  git -C "$ROOT" worktree remove --force "$WT" > /dev/null 2>&1 || true
  rm -rf -- "$OUT/wt" "$OUT/work"
  git -C "$ROOT" worktree prune > /dev/null 2>&1 || true
fi
if [[ ! -d "$WT" ]]; then
  rm -rf -- "$OUT/work"
  git -C "$ROOT" worktree add --detach "$WT" "$SHA" > /dev/null
  EXT_SRC="$ROOT/external"
  [[ -d "$EXT_SRC/swan4151" ]] || EXT_SRC="$HOME/src/swan_gpu/external"
  ln -s "$(readlink -f "$EXT_SRC")" "$WT/external"
  echo "$SHA" > "$OUT/wt.sha"
fi
mkdir -p "$WORK"
DIRTY="$(git -C "$WT" status --porcelain --untracked-files=no | wc -l)"
echo "$TAG $(date -u +%FT%TZ) sha=$SHA dirty_lines=$DIRTY" | tee -a "$LOG"
STEPS="$WORK/steps.jsonl"
APPY="$WT/tests/m1pos/test_admit_promote.py"
step() {  # step <name> <cmd...>: run once (resumable on a sha-bound step_ok + rc 0 record), record rc
  local name="$1"; shift
  if python3 -I "$APPY" --step-ok-valid "$name" --work "$WORK" --sha "$SHA" > /dev/null 2>&1; then
    echo "$TAG $name: done (resume)" | tee -a "$LOG"; return 0
  fi
  rm -f -- "$WORK/$name.step_ok"
  local t0 rc=0; t0=$(date +%s)
  echo "$TAG $(date -u +%T) $name ..." | tee -a "$LOG"
  ( cd "$WT" && "$@" ) > "$WORK/$name.log" 2>&1 || rc=$?
  printf '{"step":"%s","sha":"%s","rc":%d,"seconds":%d}\n' "$name" "$SHA" "$rc" "$(( $(date +%s) - t0 ))" >> "$STEPS"
  if [[ "$rc" == 0 ]]; then
    printf '{"step":"%s","sha":"%s","rc":0}\n' "$name" "$SHA" > "$WORK/$name.step_ok.tmp"
    mv -f -- "$WORK/$name.step_ok.tmp" "$WORK/$name.step_ok"
  fi
  echo "$TAG $name rc=$rc" | tee -a "$LOG"
  return 0
}
PIN=(taskset -c "$SWG_CPUS" nice -n 19)
NJ="$(awk -F, '{print NF}' <<< "$SWG_CPUS")"
GPU=("$ROOT/scripts/gpu_run.sh" --label m1b-admit-promote --timeout 3600 --wait 7200 --)

step selftest python3 -I tests/m1pos/test_admit_promote.py --selftest
step build_cuda bash -c "cmake --preset cuda > /dev/null && ${PIN[*]} cmake --build build/cuda -j $NJ"
step build_cpu bash -c "cmake --preset cpu > /dev/null && ${PIN[*]} cmake --build build/cpu -j $NJ"
step build_asan bash -c "cmake --preset cpu-asan > /dev/null && ${PIN[*]} cmake --build build/cpu-asan -j $NJ --target m1pos_admit"
step ctest_cuda "${GPU[@]}" bash -c "cd '$WT' && ${PIN[*]} ctest --test-dir build/cuda --output-on-failure"
step ctest_cpu bash -c "${PIN[*]} ctest --test-dir build/cpu --output-on-failure"
step audit_release "${PIN[@]}" python3 -I tests/m1pos/audit_release.py --build-cuda build/cuda --json "$WORK/audit_release.json"
step oracle_serial bash -c "[[ -x oracle/build/serial/swan.exe ]] || scripts/build_oracle.sh serial"
SERIAL="$WT/oracle/build/serial/swan.exe"
AP=(python3 -I tests/m1pos/test_admit_promote.py --root "$WT" --work "$WORK" --serial "$SERIAL" --sha "$SHA" --step)
for s in features admit_unit ptx prod_host; do
  step "ap_$s" "${AP[@]}" "$s"
done
DECKS="$(python3 -I -c "import sys; sys.path.insert(0, '$WT/tests/m1pos'); import test_admit_promote as A; print(' '.join(A.DECKS))")"
for d in $DECKS; do
  step "ap_deck_$d" "${AP[@]}" "deck_$d"
done
step ap_serve "${AP[@]}" serve
# --- verdict: strict JSON, exact census, fresh + strictly re-verified
rc=0
verdict "$WT" "$WORK" "$OUT" "$SHA" "$DIRTY" "$SERIAL" 2>&1 | tee -a "$LOG" || rc=1
if [[ "$rc" == 0 && "$KEEP" == 0 ]]; then
  git -C "$ROOT" worktree remove --force "$WT" > /dev/null 2>&1 || true
  rm -rf -- "$OUT/wt"
  git -C "$ROOT" worktree prune > /dev/null 2>&1 || true
  rm -f -- "$OUT/wt.sha"
fi
exit "$rc"
