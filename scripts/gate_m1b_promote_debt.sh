#!/usr/bin/env bash
# Pre-registered gate of lane m1b-promote-debt (dev-record; review m1b-m1pos-2026-12-07
# §3.4 / §3.7; INBOX 2026-12-07T03:45Z build_host A1 and 04:14Z BNAUT).
# Usage: scripts/gate_m1b_promote_debt.sh [--out DIR] [--keep]
#   Creates a clean detached worktree of HEAD under <out>/wt (reused when it is at the same SHA: resumable),
#   builds there (cuda full + CTest via scripts/gpu_run.sh, cpu and cpu-asan targeted, -Werror presets),
#   builds the pinned serial oracle, runs tests/m1pos/test_promote_debt.py step by step (each step resumable via
#   <out>/work/<step>.done), tests/core/test_xytst_unalloc.sh and tests/m1pos/audit_release.py, then writes
#   <out>/gate.json (strict JSON, exact check census, dirty=false required). The worktree is removed on PASS
#   (always with --keep unset after a PASS); on FAIL it stays for resume.
# Fail-closed rules (review m1b-promote-debt-2026-12-07 A1/A2): a stale gate.json is deleted before any step and
# again before scoring; the scorer's exit status is checked; gate.json is written atomically and re-verified
# strictly (sha == HEAD, dirty is False, pass is True). A step resumes only when <step>.step_ok binds (step, sha,
# rc 0) AND its last steps.jsonl record has rc 0 — the same predicate the scorer uses.
#   scripts/gate_m1b_promote_debt.sh --verdict-only <wt> <work> <out> <sha> <dirty> <serial>
#   runs only the verdict (used by test_promote_debt.py --selftest on synthetic dirs; no worktree, no steps).
set -euo pipefail
export LC_ALL=C
unset SWG_PD_PRESET
verdict() {  # verdict <wt> <work> <out> <sha> <dirty> <serial>: 0 only for a fresh, strictly verified PASS
  local wt="$1" work="$2" out="$3" sha="$4" dirty="$5" serial="$6" src=0 vrc=0
  local py="$wt/tests/m1pos/test_promote_debt.py"
  rm -f -- "$out/gate.json"
  python3 -I "$py" --score --root "$wt" --work "$work" --out "$out" --sha "$sha" --dirty "$dirty" --serial "$serial" || src=$?
  python3 -I "$py" --verify-gate "$out/gate.json" --sha "$sha" || vrc=$?
  if [[ "$src" == 0 && "$vrc" == 0 ]]; then return 0; fi
  echo "[promote-debt] verdict FAIL (scorer rc=$src, verify rc=$vrc)" >&2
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
OUT="$SWG_DATA/m1b-promote-debt/gate"
KEEP=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --out) OUT="$2"; shift 2 ;;
    --keep) KEEP=1; shift ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done
OUT="$(readlink -m "$OUT")"
case "$OUT" in "$(readlink -m "$SWG_DATA")"/*) ;; *) echo "[promote-debt] --out must be below $SWG_DATA" >&2; exit 2 ;; esac
mkdir -p "$OUT"
rm -f -- "$OUT/gate.json"  # never keep a verdict of an earlier run (A1)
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
echo "[promote-debt] $(date -u +%FT%TZ) sha=$SHA dirty_lines=$DIRTY" | tee -a "$LOG"
STEPS="$WORK/steps.jsonl"
PDPY="$WT/tests/m1pos/test_promote_debt.py"
step() {  # step <name> <cmd...>: run once (resumable on a sha-bound step_ok + rc 0 record), record rc
  local name="$1"; shift
  if python3 -I "$PDPY" --step-ok-valid "$name" --work "$WORK" --sha "$SHA" > /dev/null 2>&1; then
    echo "[promote-debt] $name: done (resume)" | tee -a "$LOG"; return 0
  fi
  rm -f -- "$WORK/$name.step_ok"
  local t0 rc=0; t0=$(date +%s)
  echo "[promote-debt] $(date -u +%T) $name ..." | tee -a "$LOG"
  ( cd "$WT" && "$@" ) > "$WORK/$name.log" 2>&1 || rc=$?
  printf '{"step":"%s","sha":"%s","rc":%d,"seconds":%d}\n' "$name" "$SHA" "$rc" "$(( $(date +%s) - t0 ))" >> "$STEPS"
  if [[ "$rc" == 0 ]]; then
    printf '{"step":"%s","sha":"%s","rc":0}\n' "$name" "$SHA" > "$WORK/$name.step_ok.tmp"
    mv -f -- "$WORK/$name.step_ok.tmp" "$WORK/$name.step_ok"
  fi
  echo "[promote-debt] $name rc=$rc" | tee -a "$LOG"
  return 0
}
PIN=(taskset -c "$SWG_CPUS" nice -n 19)
NJ="$(awk -F, '{print NF}' <<< "$SWG_CPUS")"
GPU=("$ROOT/scripts/gpu_run.sh" --label m1b-promote-debt --timeout 2400 --)

step selftest python3 -I tests/m1pos/test_promote_debt.py --selftest
step build_cuda bash -c "cmake --preset cuda > /dev/null && ${PIN[*]} cmake --build build/cuda -j $NJ"
step build_cpu bash -c "cmake --preset cpu > /dev/null && ${PIN[*]} cmake --build build/cpu -j $NJ --target swgcore swg_host m1pos_admit m1pos_unit test_abi"
step build_asan bash -c "cmake --preset cpu-asan > /dev/null && ${PIN[*]} cmake --build build/cpu-asan -j $NJ --target m1pos_admit m1pos_unit test_abi"
step ctest_cuda "${GPU[@]}" bash -c "cd '$WT' && ctest --test-dir build/cuda --output-on-failure"
step unit_cpu bash -c "build/cpu/m1pos_admit && build/cpu/m1pos_unit"
step unit_asan bash -c "build/cpu-asan/m1pos_unit"
step audit_release "${PIN[@]}" python3 -I tests/m1pos/audit_release.py --build-cuda build/cuda --json "$WORK/audit_release.json"
step oracle_serial bash -c "[[ -x oracle/build/serial/swan.exe ]] || scripts/build_oracle.sh serial"
SERIAL="$WT/oracle/build/serial/swan.exe"
PD=(python3 -I tests/m1pos/test_promote_debt.py --root "$WT" --work "$WORK" --serial "$SERIAL" --sha "$SHA" --step)
step pd_admit_unit "${PD[@]}" admit_unit
step pd_release_env "${PD[@]}" release_env
step pd_build_host "${PD[@]}" build_host
for d in refrac haringvliet01 m1b_sbot m1b_surf m1b_wind_cap m1b_wcap_calm m1b_nl_triad_lta canairy_parent canairy_nest; do
  step "pd_deck_$d" "${PD[@]}" "deck_$d"
done
step xytst bash tests/core/test_xytst_unalloc.sh --out "$WORK/xytst"

# --- verdict: strict JSON, exact census, fresh + strictly re-verified (A1)
rc=0
verdict "$WT" "$WORK" "$OUT" "$SHA" "$DIRTY" "$SERIAL" 2>&1 | tee -a "$LOG" || rc=1
if [[ "$rc" == 0 && "$KEEP" == 0 ]]; then
  git -C "$ROOT" worktree remove --force "$WT" > /dev/null 2>&1 || true
  rm -rf -- "$OUT/wt"
  git -C "$ROOT" worktree prune > /dev/null 2>&1 || true
  rm -f -- "$OUT/wt.sha"
fi
exit "$rc"
