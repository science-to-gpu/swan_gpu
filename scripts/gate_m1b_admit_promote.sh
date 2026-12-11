#!/usr/bin/env bash
# Promotion gate of the strict gpu-validated feature rows (lane m1b-admit-promote; repaired by lane m2-promote-judge-fix:
# 34 strict gpu-validated + 7 gpu-implemented rows, 50 admission probes, exact named CTest inventory, post-#28 rows with
# adjacent negatives, 14293d2 / ec73f8b hotfix witnesses, identity-bound resume records).
# Usage: scripts/gate_m1b_admit_promote.sh [--out DIR] [--keep] [--label GPU_LABEL] [--oracle-attest FILE]
#   Creates a clean detached worktree of HEAD under <out>/wt (reused when at the same SHA: resumable) and runs, in order:
#     key_src    = identity of the source (git head + dirty, SWG_CUDA_ARCH, CMake validated archs, CMakePresets /
#                  CMakeLists / oracle pin digests, toolchain versions, GPU name + driver):  selftest, oracle_serial
#     key_oracle = key_src + serial executable sha256 + pin / attestation digest:  build_cuda, build_cpu, build_asan
#                  (the oracle is built first: ctest qcm_cpu links oracle/build/serial/SwanQCM.o), ap_prod_host
#     key_bin    = key_oracle + sha256 of every judged binary / DSO (build/{cuda,cpu,cpu-asan} executables + .so, the
#                  release prod host):  ctest_cuda (GPU), ctest_cpu, audit_release, every test_admit_promote.py step
#   Every steps.jsonl record, <step>.step_ok and <step>.done carries the key of its phase (<work>/ident.json); a step is
#   resumed only when its LAST record has rc 0 and the CURRENT key, so a record of another arch / profile / toolchain /
#   binary / oracle / commit is never reused; the scorer recomputes the live identity and requires ident.json == live.
#   --oracle-attest FILE: a reviewed cross-host oracle attestation (E35; never a repin of cmake/oracle_pin.txt): strict
#   JSON checked by test_admit_promote.py oracle_status (same tarball / flags / pinned sha, reviewed, ledger DECISION);
#   the runtime proof is serial.reproduces_reference on every suite deck.
#   GPU work only through scripts/gpu_run.sh --label <GPU_LABEL> (default m1b-admit-promote) with bounded timeouts.
#   The worktree is removed after a PASS (unless --keep); on FAIL it stays for resume. scripts/agent/disk_check.sh is
#   project-wide (other lanes) and is run by the author after the gate, not scored here.
# Fail-closed rules: a stale gate.json is deleted before any step and again before scoring; the scorer's exit status is
# checked; gate.json is written atomically and re-verified strictly (sha == HEAD, dirty is False, pass is True, every
# check ok is True, identity == ident.json of a clean checkout of HEAD). Run-scoped logs are replaced per attempt; a step
# with a non-zero rc never leaves a step_ok.
#   scripts/gate_m1b_admit_promote.sh --verdict-only <wt> <work> <out> <sha> <dirty> <serial> <attest|->
#   runs only the verdict (used by test_admit_promote.py --selftest on synthetic dirs; no worktree, no steps).
#   scripts/gate_m1b_admit_promote.sh --step-selftest <dir> <ignore-term 0|1>
#   runs the real step()/signal machinery on one sleeping fixture step (A3 probe of run_sm120_release_slot.sh --selftest).
# Env: SWG_PRESTAGE_CPU_ONLY=1 (set by the sm_120 slot prestage): no CUDA device visible, stop at the first non-GPU failure.
set -euo pipefail
export LC_ALL=C
TAG="[admit-promote]"
verdict() {  # verdict <wt> <work> <out> <sha> <dirty> <serial> <attest|->: 0 only for a fresh, strictly verified PASS
  local wt="$1" work="$2" out="$3" sha="$4" dirty="$5" serial="$6" attest="$7" src=0 vrc=0
  local py="$wt/tests/m1pos/test_admit_promote.py"
  local att=()
  [[ "$attest" == "-" ]] || att=(--oracle-attest "$attest")
  rm -f -- "$out/gate.json"
  python3 -I "$py" --score --live-ident --root "$wt" --work "$work" --out "$out" --sha "$sha" --dirty "$dirty" \
    --serial "$serial" "${att[@]}" || src=$?
  python3 -I "$py" --verify-gate "$out/gate.json" --sha "$sha" --ident-file "$work/ident.json" || vrc=$?
  if [[ "$src" == 0 && "$vrc" == 0 ]]; then return 0; fi
  echo "$TAG verdict FAIL (scorer rc=$src, verify rc=$vrc)" >&2
  return 1
}
# Pass-1 A3 (lane sm120-slot-harden): every step runs in the background under its own `timeout` (a NEW process group, as
# are the nested timeouts / lock wrappers inside it), so killing the gate's group never reached a running step. On
# TERM / INT / HUP / EXIT the gate now freezes (SIGSTOP) the step's whole descendant tree, sends TERM, resumes it, waits
# up to 30 s and SIGKILLs every survivor, then reaps: no step process outlives the gate and none writes after it stopped.
STEP_PID=""
KILL_GRACE="${SWG_GATE_KILL_GRACE:-30}"; [[ "$KILL_GRACE" =~ ^[1-9][0-9]{0,2}$ ]] || KILL_GRACE=30
PRESTAGE_CPU_ONLY=0
descendants() {  # descendants <pid>: every live descendant pid (PPid tree of ps), one per line
  ps -e -o pid=,ppid= | awk -v r="$1" '{k[NR]=$1; p[NR]=$2} END{q[r]=1; ch=1; while (ch) {ch=0; for (i=1;i<=NR;i++)
    if ((p[i] in q) && !(k[i] in q)) {q[k[i]]=1; ch=1}} for (x in q) if (x != r) print x}'
}
kill_tree() {  # kill_tree <pid>: stop, terminate, reap <pid> and all its descendants (bounded: 30 s grace, then SIGKILL)
  local root="$1" all="" ds i n=0
  kill -0 "$root" 2>/dev/null || return 0
  for i in 1 2 3 4; do  # freeze the tree level by level: a stopped process forks nothing new
    ds="$(descendants "$root")"; all="$(printf '%s\n' "$root" $all $ds | sort -un)"
    kill -STOP $all 2>/dev/null || true
  done
  kill -TERM $all 2>/dev/null || true; kill -CONT $all 2>/dev/null || true
  while (( n < KILL_GRACE )); do
    ds=""; for i in $all; do kill -0 "$i" 2>/dev/null && ds+=" $i"; done
    [[ -z "$ds" ]] && break
    sleep 1; n=$((n + 1))
  done
  [[ -z "$ds" ]] || { kill -KILL $ds 2>/dev/null || true; echo "$TAG SIGKILL after ${KILL_GRACE} s:$ds" >> "$LOG"; }
  wait "$root" 2>/dev/null || true
}
on_gate_signal() {  # $1 = exit status (130 INT, 143 TERM, 129 HUP)
  trap - TERM INT HUP
  if [[ -n "$STEP_PID" ]]; then echo "$TAG $(date -u +%T) interrupted: stopping step tree of pid $STEP_PID" >> "$LOG"; kill_tree "$STEP_PID"; STEP_PID=""; fi
  exit "$1"
}
install_step_traps() {
  trap 'on_gate_signal 130' INT; trap 'on_gate_signal 143' TERM; trap 'on_gate_signal 129' HUP
  trap '[[ -z "$STEP_PID" ]] || kill_tree "$STEP_PID"' EXIT
}
step() {  # step <name> <key> <cmd...>: run once (resumable on a step_ok + rc 0 record bound to sha AND key), record rc
  local name="$1" key="$2"; shift 2
  if python3 -I "$APPY" --step-ok-valid "$name" --work "$WORK" --sha "$SHA" --key "$key" > /dev/null 2>&1; then
    echo "$TAG $name: done (resume)" | tee -a "$LOG"; return 0
  fi
  rm -f -- "$WORK/$name.step_ok"
  # Pass-2 A1: a step that runs starts without the previous attempt's evidence: the check records / .done that
  # test_admit_promote.py writes for an ap_<s> step (checks.<s>.jsonl, <s>.done) are deleted, so a crash before the new
  # records exist leaves NO checks (step-classify: CPU failure) instead of inheriting an old GPU refusal
  if [[ "$name" == ap_* ]]; then rm -f -- "$WORK/checks.${name#ap_}.jsonl" "$WORK/${name#ap_}.done"; fi
  local t0 rc=0; t0=$(date +%s)
  echo "$TAG $(date -u +%T) $name ..." | tee -a "$LOG"
  ( cd "$WT" && exec timeout --kill-after=60 14400 "$@" ) > "$WORK/$name.log" 2>&1 < /dev/null &
  STEP_PID=$!
  wait "$STEP_PID" || rc=$?
  STEP_PID=""
  printf '{"step":"%s","sha":"%s","key":"%s","rc":%d,"seconds":%d}\n' "$name" "$SHA" "$key" "$rc" "$(( $(date +%s) - t0 ))" >> "$STEPS"
  if [[ "$rc" == 0 ]]; then
    printf '{"step":"%s","sha":"%s","key":"%s","rc":0}\n' "$name" "$SHA" "$key" > "$WORK/$name.step_ok.tmp"
    mv -f -- "$WORK/$name.step_ok.tmp" "$WORK/$name.step_ok"
  fi
  echo "$TAG $name rc=$rc" | tee -a "$LOG"
  if [[ "$rc" != 0 && "$PRESTAGE_CPU_ONLY" == 1 ]]; then
    local why crc=0
    why="$(python3 -I "$WT/scripts/release/sm120_slot_lib.py" --root "$WT" step-classify --work "$WORK" --step "$name" 2>&1)" || crc=$?
    if [[ "$crc" != 0 ]]; then
      echo "$TAG PRESTAGE STOP: $name failed outside the GPU refusal: $why" | tee -a "$LOG" >&2
      exit 1
    fi
    echo "$TAG $name pending GPU (refused by the prestage stub)" | tee -a "$LOG"
  fi
  return 0
}
if [[ "${1:-}" == "--step-selftest" ]]; then
  # A3 fixture (scripts/release/run_sm120_release_slot.sh --selftest): the REAL step()/trap machinery on one step whose
  # substep sits in its own nested `timeout` process group and appends a tick every 0.2 s to <dir>/ticks until killed.
  # <ignore-term 0|1>: the substep ignores SIGTERM (exercises the SIGKILL escalation).
  [[ $# -eq 3 && -d "$2" ]] || { echo "usage: $0 --step-selftest <dir> <ignore-term 0|1>" >&2; exit 2; }
  WT="$2"; WORK="$2"; LOG="$2/gate.log"; STEPS="$2/steps.jsonl"; SHA="$(printf '0%.0s' {1..40})"; APPY="$2/no_such_scorer.py"
  install_step_traps
  ign=""; [[ "$3" == 1 ]] && ign="trap '' TERM;"
  step sleeper "$(printf 'a%.0s' {1..64})" timeout 600 bash -c "$ign"' while :; do date +%s%N >> "$0/ticks"; sleep 0.1; done' "$2"
  exit 0
fi
if [[ "${1:-}" == "--step-retry-selftest" ]]; then
  # Pass-2 A1 fixture (sm120_slot_lib.py selftest): the REAL step() under SWG_PRESTAGE_CPU_ONLY=1 on a retry of GPU step
  # <step> whose command is <work>/attempt.sh (it may leave old checks.<s>.jsonl alone and crash), then a next step that
  # touches <work>/next_ran. The classifier is this checkout's scripts/release/sm120_slot_lib.py step-classify.
  [[ $# -eq 3 && -d "$2" && "$3" == ap_* ]] || { echo "usage: $0 --step-retry-selftest <work> <ap_step>" >&2; exit 2; }
  WT="$(cd "$(dirname "$0")/.." && pwd)"; WORK="$2"; LOG="$2/gate.log"; STEPS="$2/steps.jsonl"; SHA="$(printf '0%.0s' {1..40})"
  APPY="$2/no_such_scorer.py"; PRESTAGE_CPU_ONLY=1
  install_step_traps
  step "$3" "$(printf 'a%.0s' {1..64})" bash "$2/attempt.sh" "$2"
  step ap_selftest_next "$(printf 'a%.0s' {1..64})" bash -c 'touch "$0/next_ran"' "$2"
  exit 0
fi
if [[ "${1:-}" == "--verdict-only" ]]; then
  [[ $# -eq 8 ]] || { echo "usage: $0 --verdict-only <wt> <work> <out> <sha> <dirty> <serial> <attest|->" >&2; exit 2; }
  shift
  vr=0; verdict "$@" || vr=$?
  exit "$vr"
fi
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/scripts/host.sh"
OUT="$SWG_DATA/m1b-admit-promote/gate"
KEEP=0
LABEL="m1b-admit-promote"
ATTEST="-"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --out) OUT="$2"; shift 2 ;;
    --keep) KEEP=1; shift ;;
    --label) LABEL="$2"; shift 2 ;;
    --oracle-attest) ATTEST="$(readlink -e "$2")" || { echo "$TAG no attestation file $2" >&2; exit 2; }; shift 2 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done
[[ "$LABEL" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "$TAG bad --label" >&2; exit 2; }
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
echo "$TAG $(date -u +%FT%TZ) sha=$SHA dirty_lines=$DIRTY label=$LABEL attest=$ATTEST" | tee -a "$LOG"
STEPS="$WORK/steps.jsonl"
APPY="$WT/tests/m1pos/test_admit_promote.py"
SERIAL="$WT/oracle/build/serial/swan.exe"
ATT=()
[[ "$ATTEST" == "-" ]] || ATT=(--oracle-attest "$ATTEST")
ident() {  # ident <phase>: compute the live identity up to <phase>, write <work>/ident.json, print the phase digest
  local k
  k="$(python3 -I "$APPY" --ident "$1" --root "$WT" --work "$WORK" --serial "$SERIAL" "${ATT[@]}")"
  [[ "$k" =~ ^[0-9a-f]{64}$ ]] || { echo "$TAG ident $1 failed" >&2; exit 1; }
  echo "$TAG $1=$k" >> "$LOG"
  printf '%s' "$k"
}
install_step_traps
# Pass-1 A1: under the sm_120 slot prestage (SWG_PRESTAGE_CPU_ONLY=1, GPU lock replaced by a refusing stub) the gate STOPS
# at the first step that failed for any reason other than the stub's GPU refusal (classified by the checkout's own
# scripts/release/sm120_slot_lib.py step-classify: exact GPU allowlist, refusal evidence, no failed CPU / crash check), and
# no CUDA device is visible to any step.
PRESTAGE_CPU_ONLY="${SWG_PRESTAGE_CPU_ONLY:-0}"
[[ "$PRESTAGE_CPU_ONLY" == 0 || "$PRESTAGE_CPU_ONLY" == 1 ]] || { echo "$TAG bad SWG_PRESTAGE_CPU_ONLY" >&2; exit 2; }
if [[ "$PRESTAGE_CPU_ONLY" == 1 ]]; then export CUDA_VISIBLE_DEVICES=""; fi
PIN=(taskset -c "$SWG_CPUS" nice -n 19)
NJ="$(awk -F, '{print NF}' <<< "$SWG_CPUS")"
GPU=("$ROOT/scripts/gpu_run.sh" --label "$LABEL" --timeout 3600 --wait 7200 --)
# S2 (Review #5): the exact CTest inventory holds TSan tests (exec_queue_threads_tsan, _weak_orders_race); GCC 14 libtsan
# dies with "FATAL: ThreadSanitizer: unexpected memory mapping" under Linux 7.x high-entropy ASLR (FINDINGS E22) and
# Ubuntu 6.8+ vm.mmap_rnd_bits=32 (E40(d)): run ctest with ASLR off for its process tree, as gate_m6_fullphys_speed.sh:115.
NOASLR=""
if command -v setarch > /dev/null 2>&1 && setarch "$(uname -m)" -R true > /dev/null 2>&1; then NOASLR="setarch $(uname -m) -R"; fi
echo "$TAG ctest wrapper: ${NOASLR:-none (setarch unavailable)}" >> "$LOG"
AP=(python3 -I tests/m1pos/test_admit_promote.py --root "$WT" --work "$WORK" --serial "$SERIAL" --sha "$SHA" --label "$LABEL")

# --- phase key_src
KEY_SRC="$(ident key_src)"
step selftest "$KEY_SRC" python3 -I tests/m1pos/test_admit_promote.py --selftest
# Pass-1 A1: a step that runs (no valid resume record) always starts from an EMPTY build directory: a cached
# SWG_CUDA_ARCH / toolchain in CMakeCache.txt or the objects of an interrupted build (whose warnings went to an
# overwritten log) can never survive into a new verdict.  Exact paths inside the gate's own detached worktree only.
case "$WT" in "$OUT"/wt) ;; *) echo "$TAG worktree path $WT not below $OUT" >&2; exit 2 ;; esac
step oracle_serial "$KEY_SRC" bash -c "rm -rf -- '$WT/oracle/build/serial' && ${PIN[*]} timeout 1800 scripts/build_oracle.sh serial"
# --- phase key_oracle
KEY_ORACLE="$(ident key_oracle)"
step build_cuda "$KEY_ORACLE" bash -c "rm -rf -- '$WT/build/cuda' && cmake --preset cuda > /dev/null && ${PIN[*]} cmake --build build/cuda -j $NJ"
step build_cpu "$KEY_ORACLE" bash -c "rm -rf -- '$WT/build/cpu' && cmake --preset cpu > /dev/null && ${PIN[*]} cmake --build build/cpu -j $NJ"
step build_asan "$KEY_ORACLE" bash -c "rm -rf -- '$WT/build/cpu-asan' && cmake --preset cpu-asan > /dev/null && ${PIN[*]} cmake --build build/cpu-asan -j $NJ --target m1pos_admit"
step ap_prod_host "$KEY_ORACLE" "${AP[@]}" --key "$KEY_ORACLE" --step prod_host
# --- phase key_bin
KEY_BIN="$(ident key_bin)"
step ctest_cuda "$KEY_BIN" "${GPU[@]}" bash -c "cd '$WT' && ${PIN[*]} $NOASLR ctest --test-dir build/cuda --output-on-failure"
step ctest_cpu "$KEY_BIN" bash -c "${PIN[*]} $NOASLR ctest --test-dir build/cpu --output-on-failure"
step audit_release "$KEY_BIN" "${PIN[@]}" python3 -I tests/m1pos/audit_release.py --build-cuda build/cuda --json "$WORK/audit_release.json"
APS="$(python3 -I -c "import sys; sys.path.insert(0, '$WT/tests/m1pos'); import test_admit_promote as A; print(' '.join(s for s in A.AP_STEPS if s != 'prod_host'))")"
for s in $APS; do
  step "ap_$s" "$KEY_BIN" "${AP[@]}" --key "$KEY_BIN" --step "$s"
done
# --- verdict: strict JSON, exact census, identity == live state, fresh + strictly re-verified
rc=0
verdict "$WT" "$WORK" "$OUT" "$SHA" "$DIRTY" "$SERIAL" "$ATTEST" 2>&1 | tee -a "$LOG" || rc=1
if [[ "$rc" == 0 && "$KEEP" == 0 ]]; then
  git -C "$ROOT" worktree remove --force "$WT" > /dev/null 2>&1 || true
  rm -rf -- "$OUT/wt"
  git -C "$ROOT" worktree prune > /dev/null 2>&1 || true
  rm -f -- "$OUT/wt.sha"
fi
exit "$rc"
