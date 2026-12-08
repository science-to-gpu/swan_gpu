#!/usr/bin/env bash
# V4-PROD four-layer fast-mode physics validation gate (lane m1b-v4-prod; L0163 + L0168; contract tests/v4_prod/v4_manifest.json).
#
#   scripts/gate_v4_prod.sh --cpu-only                       = --mode cpu-selfcheck (gpu_commands == 0)
#   scripts/gate_v4_prod.sh --mode gpu --bin <cuda build dir> [--exe <hosted prod swangpu>]
#
# cpu-selfcheck: builds the attested oracles (serial pin bbd80445..., ref64 REAL*8, twin fma), runs the 4 Layer-1 anchors
#   (serial32 pristine + BLOCK-stripped proof + ref64 with the ref64 parent -> nest chain), rebuilds the band cache and checks
#   it against the committed tests/v4_prod/v4_bands.json, judges serial / ref64 controls and the fma twin on Layers 1-3,
#   runs the four mandatory mutants and the judge/scorer negatives, and scores the complete census (v4_score.py).
# gpu (lane m1b-v4-prod-gpu): the CPU chain above runs UNCHANGED (same receipts as --cpu-only: mode cpu-selfcheck, twin fma,
#   zero GPU commands; scored first into W/gate.json, a PASSed --cpu-only work dir of the same commit is resumed through its
#   receipts when SWG_V4_KEEP_RUNS=1 kept its runs), then the GPU candidate chain W/gpu/ (tests/v4_prod/v4_gpu.py, own receipts):
#   gpu_attest (prod host DT_NEEDED/ldd/SHA-256 + fail-first strict host refused statically AND live), gpu_runs (hosted
#   $EXE = $BIN/val_prod/host/swangpu -> libswg_host_prod.so, SWG_BACKEND=cuda SWG_FALLBACK=none SWG_ADMIT=implemented, every
#   run attested from swg_run.jsonl: Layer-2 decks, forced-18, nest chained from the GPU parent, Layer-4a 100-iteration forced
#   haringvliet01 + its serial32 twin), gpu_scene (Layer-3 surrogate + cold re-score), gpu_judge (layer1/2/3 of variant gpu),
#   gpu_batch (Layer-4b B = 1/64/65 batch_tool cuda), layer4; scored by v4_gpu.py score into W/gpu/gate.json.  Every GPU
#   command goes through scripts/gpu_run.sh --label m1b-v4-prod-gpu and is logged (wall inside the lock) in W/gpu/gpu_cmds.tsv.
# SWG_EXTERNAL: directory linked as external/ when the checkout has none (else scripts/fetch_swan.sh).
# Work: $SWG_DATA/m1b-v4-prod/gate/<commit12>[-dirty]/.  Resumable through RECEIPTS only (tests/v4_prod/v4_receipt.py, Sol r1
#   Class A #1): a step is skipped when W/receipts/<step>.json verifies (same commit, mode, configuration, code hash and
#   earlier receipts, rc 0, every required output present with its recorded SHA-256, every run.json exit 0 + norm_end);
#   otherwise it is redone (r2: the receipt hashes EVERY file of every run / scene directory; a run inside a redone step is
#   reused only through its all-file seal).  steps.tsv holds exactly one line per step (the scorer rejects duplicates).  Bulk run
#   directories are deleted after scoring; gate.json, the score inputs and the cache (~15 MB) are kept.  Exit 0 only on PASS.
# Host attestation (lane m2-cp2-v4-xhost, FINDINGS E16): the oracles step accepts the serial ELF of ANY host whose
#   fingerprints match the pinned tarball / patches / flags / compile lines (v4_receipt.py host-mode); the cache step then
#   records host_attestation in W/cache_check.json: exact_elf_pin (serial ELF == pin, bands identical) or
#   cross_host_bitexact_hotfiles (bands bit-exact except the per-anchor host ELF hashes, every case.json reference output
#   reproduced); the scorer re-derives it into W/gate.json.  tests/v4_prod/v4_bands.json is never rewritten.
# CPU sets: SWG_CPUS may be a taskset list with ranges ("4-9,14-19", "4-19"); it is expanded and dealt alternately to the two
#   worker queues C0 / C1 (disjoint whenever it holds >= 2 CPUs; SMT sibling pairs stay together on symmetric lists).
#   scripts/gate_v4_prod.sh --split-cpus <list> prints "C0 C1" and exits (no host.sh, no work dir).
set -euo pipefail
export LC_ALL=C
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
split_cpus() {  # split_cpus <taskset cpu list> -> "C0 C1" (comma lists), rc 2 on a malformed / empty / duplicate list
  local t i a b; local -a toks out0=() out1=() all=(); local -A seen=()
  # r1 (Neon minor #1): whole-list grammar, so an empty comma segment ("4,5,", ",4", "4,,5") is malformed, never dropped
  [[ "$1" =~ ^[0-9]+(-[0-9]+)?(,[0-9]+(-[0-9]+)?)*$ ]] || return 2
  IFS=, read -r -a toks <<< "$1"
  for t in "${toks[@]}"; do
    if [[ "$t" =~ ^([0-9]+)-([0-9]+)$ ]]; then a=$((10#${BASH_REMATCH[1]})); b=$((10#${BASH_REMATCH[2]})); (( a <= b && b - a < 4096 )) || return 2
    elif [[ "$t" =~ ^[0-9]+$ ]]; then a=$((10#$t)); b=$a
    else return 2; fi
    for ((i = a; i <= b; i++)); do [[ -z "${seen[$i]:-}" ]] || return 2; seen[$i]=1; all+=("$i"); done
  done
  (( ${#all[@]} > 0 )) || return 2
  for ((i = 0; i < ${#all[@]}; i++)); do if (( i % 2 == 0 )); then out0+=("${all[$i]}"); else out1+=("${all[$i]}"); fi; done
  (( ${#out1[@]} > 0 )) || out1=("${out0[@]}")
  local IFS=,; echo "${out0[*]} ${out1[*]}"
}
MODE=cpu-selfcheck; BIN=""; EXE=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --cpu-only) MODE=cpu-selfcheck ;;
    --mode) MODE="$2"; shift ;;
    --bin) BIN="$2"; shift ;;
    --exe) EXE="$2"; shift ;;
    --split-cpus) split_cpus "${2:-}" || { echo "malformed cpu list '${2:-}'" >&2; exit 2; }; exit 0 ;;
    *) sed -n 2,14p "$0" >&2; exit 2 ;;
  esac; shift
done
[[ "$MODE" == cpu-selfcheck || "$MODE" == gpu ]] || { echo "mode must be cpu-selfcheck or gpu" >&2; exit 2; }
export SWG_CPUS="${SWG_CPUS:-4,10}"
source "$ROOT/scripts/host.sh" >/dev/null
STRICT_EXE=""; BATCH_TOOL=""
if [[ $MODE == gpu ]]; then
  [[ -n "$BIN" ]] || { echo "--mode gpu needs --bin <cuda build dir>" >&2; exit 2; }
  BIN="$(readlink -f "$BIN")"; EXE="$(readlink -f "${EXE:-$BIN/val_prod/host/swangpu}")"
  STRICT_EXE="$BIN/val/host/swangpu"; BATCH_TOOL="$BIN/batch_tool"
  for f in "$EXE" "$STRICT_EXE" "$BATCH_TOOL"; do [[ -x "$f" ]] || { echo "missing $f" >&2; exit 2; }; done
fi
SPLIT="$(split_cpus "$SWG_CPUS")" || { echo "[gate-v4] malformed SWG_CPUS '$SWG_CPUS'" >&2; exit 2; }
read -r C0 C1 <<< "$SPLIT"
PY="${SWG_PY:-python3}"
cd "$ROOT"
if [[ ! -e external ]]; then   # detached checkout: link the pristine tarball tree (never edited) or fetch it
  if [[ -n "${SWG_EXTERNAL:-}" ]]; then ln -s "$SWG_EXTERNAL" external; else scripts/fetch_swan.sh >/dev/null; fi
fi
COMMIT="$(git rev-parse HEAD)"; DIRTY=0; [[ -z "$(git status --porcelain)" ]] || DIRTY=1
W="${SWG_GATE_ROOT:-$SWG_DATA/m1b-v4-prod/gate}/${COMMIT:0:12}$([[ $DIRTY == 1 ]] && echo -dirty || true)"
mkdir -p "$W/receipts" "$W/logs" "$W/runs" "$W/l1" "$W/l2" "$W/l3"
rm -f -- "$W/gate.json"                       # never leave (or publish) a stale verdict
TWIN=fma
CMODE=cpu-selfcheck   # the CPU chain is identical in both modes (its receipts, scorer and gpu_commands == 0); --mode gpu adds W/gpu/
RCPT=( "$PY" -W ignore tests/v4_prod/v4_receipt.py --work "$W" --commit "$COMMIT" --mode "$CMODE" --twin "$TWIN" --exe "" )
GPU_COMMANDS=0        # GPU commands issued by the CPU chain: none exist in it (no gpu_run.sh call below the GPU chain)
T0=$(date +%s)
echo "[gate-v4] mode=$MODE commit=${COMMIT:0:12} dirty=$DIRTY work=$W cpus=$SWG_CPUS (C0=$C0 C1=$C1)"
step() {  # step <name> <fn>: skipped only on a VERIFIED receipt; the receipt is written only after rc 0 + verified outputs
  local n="$1"; shift
  if "${RCPT[@]}" verify --step "$n" > "$W/logs/$n.receipt" 2>&1; then echo "[gate-v4] $n: receipt verified (resume)"; return 0; fi
  [[ -e "$SWG_DATA/PAUSE" ]] && { echo "[gate-v4] PAUSED"; exit 3; }
  rm -f -- "$W/receipts/$n.json"
  local t=$(date +%s) rc=0
  "$@" > "$W/logs/$n.log" 2>&1 || rc=$?
  if [[ $rc == 0 ]]; then "${RCPT[@]}" write --step "$n" --rc 0 >> "$W/logs/$n.receipt" 2>&1 || rc=98; fi   # 98: outputs incomplete
  touch "$W/steps.tsv"; awk -F'\t' -v n="$n" '$1 != n' "$W/steps.tsv" > "$W/steps.tsv.tmp"
  printf "%s\t%s\t%s\n" "$n" "$rc" "$(( $(date +%s) - t ))" >> "$W/steps.tsv.tmp"; mv -f -- "$W/steps.tsv.tmp" "$W/steps.tsv"
  echo "[gate-v4] $n: rc=$rc ($(( $(date +%s) - t )) s)"
  return 0
}
DECKS=$("$PY" -c "import sys;sys.path.insert(0,'tests/v4_prod');import v4lib as L;print(' '.join(L.load_strict('tests/v4_prod/v4_manifest.json')['layer2']['decks']))")
ANCH=$("$PY" -c "import sys;sys.path.insert(0,'tests/v4_prod');import v4lib as L;print(' '.join(a['id']+':'+a['case'] for a in L.load_strict('tests/v4_prod/v4_manifest.json')['anchors']))")
R="$W/runs"
# a run is reused only when run.json records exit 0 + norm_end AND every file of the run equals its seal (r2, Sol Pass-2 #1:
# an edited console.log / PRINT / MAT / input makes the run stale -> rerun, never re-receipted as is)
runok() { "$PY" -W ignore tests/v4_prod/v4_receipt.py runok --run "$1" 2>/dev/null; }
runseal() { "$PY" -W ignore tests/v4_prod/v4_receipt.py seal --run "$1"; }
runq() {  # runq <cpu> <job...>  job = case:variant[:mode]   mode: pristine (run_case.sh) | strip | chain | forced
  local cpu="$1"; shift; local rc=0
  for j in "$@"; do
    IFS=: read -r c v m <<< "$j"; local d="$R/$c-$v"; [[ "$m" == strip ]] && d="$R/$c-serialstrip"; [[ "$m" == forced ]] && d="$R/$c-$v-forced"
    runok "$d" && continue                     # resume: only a sealed run (run.json exit 0 + norm_end, files == seal)
    rm -rf -- "$d"; rm -f -- "$d.seal.json"
    case "$m" in
      pristine) SWG_CPUS=$cpu scripts/run_case.sh "$c" "$v" "$d" > "$d.log" 2>&1 || rc=1 ;;
      strip)    SWG_CPUS=$cpu V4_STRIP_BLOCK=1 tests/v4_prod/run_anchor.sh "$c" "$v" "$d" > "$d.log" 2>&1 || rc=1 ;;
      chain)    SWG_CPUS=$cpu tests/v4_prod/run_anchor.sh "$c" "$v" "$d" "$R/canairy_parent-$v/nestbnd_20260320_06" > "$d.log" 2>&1 || rc=1 ;;
      ref)      SWG_CPUS=$cpu tests/v4_prod/run_anchor.sh "$c" "$v" "$d" > "$d.log" 2>&1 || rc=1 ;;
      forced)   SWG_CPUS=$cpu V4_STRIP_BLOCK=0 V4_FORCE_ITERS=18 V4_FORCE_STOPC="0.005 0.01 0.005" tests/v4_prod/run_anchor.sh "$c" "$v" "$d" > "$d.log" 2>&1 || rc=1 ;;
    esac
    runseal "$d" >> "$d.log" 2>&1 || true      # seal only a run whose run.json records exit 0 + norm_end
    runok "$d" || { rc=1; echo "[gate-v4] run $d failed (run.json not exit 0 + norm_end, or unsealed)"; }
  done
  return $rc
}
do_oracles() {
  scripts/build_oracle.sh serial && scripts/build_oracle.sh ref64 && oracle/tools/build_variant.sh fma || return 1
  # r4: the shared strict parser (v4lib.parse_kv_strict; duplicate key / malformed / control byte / bad UTF-8 -> fail), never grep;
  # xhost: every fingerprint key of serial / ref64 / fma vs the pin + manifest; prints exact_elf_pin | cross_host_bitexact_hotfiles
  "$PY" -W ignore tests/v4_prod/v4_receipt.py host-mode
}
do_anchors() {
  local q0=() q1=()
  for a in $ANCH; do c=${a#*:}; q0+=("$c:serial:pristine" "$c:serial:strip"); done
  for a in $ANCH; do c=${a#*:}; [[ $c == canairy_nest ]] && q1+=("$c:ref64:chain") || q1+=("$c:ref64:ref"); done
  runq "$C0" "${q0[@]}" & local p0=$!
  runq "$C1" "${q1[@]}" & local p1=$!
  local r0=0 r1=0; wait $p0 || r0=1; wait $p1 || r1=1; (( r0 == 0 && r1 == 0 ))
}
do_cache() {
  local rc=0
  "$PY" -W ignore tests/v4_prod/build_ref64_cache.py --runs "$R" --cache "$W/cache" --bands "$W/v4_bands.json" --check tests/v4_prod/v4_bands.json || rc=$?
  # xhost: W/cache_check.json = bands identity under the host mode + every case.json reference output of the serial anchors
  "$PY" -W ignore tests/v4_prod/v4_receipt.py cache-check --work "$W" || rc=1
  return $rc
}
do_layer2_runs() {
  local q0=() q1=()
  for c in $DECKS; do q0+=("$c:serial:pristine"); q1+=("$c:fma:pristine"); done
  q0+=("haringvliet01:serial:forced"); q1+=("haringvliet01:fma:forced")
  runq "$C0" "${q0[@]}" & local p0=$!
  runq "$C1" "${q1[@]}" & local p1=$!
  local r0=0 r1=0; wait $p0 || r0=1; wait $p1 || r1=1; (( r0 == 0 && r1 == 0 ))
}
do_layer1() {
  local rc=0 vs="serial ref64 fma"
  for a in $ANCH; do id=${a%%:*}; c=${a#*:}
    for v in $vs; do
      rm -f -- "$W/l1/$id.$v.json"
      "$PY" -W ignore tests/v4_prod/v4_judge.py layer1 --bands "$W/v4_bands.json" --cache "$W/cache" --anchor "$id" --cand "$R/$c-$v" --out "$W/l1/$id.$v.json" || true
      [[ -f "$W/l1/$id.$v.json" ]] || rc=1
    done
  done
  return $rc
}
do_layer2() {
  local rc=0 vs="serial fma"
  for c in $DECKS; do for v in $vs; do
    rm -f -- "$W/l2/$c.$v.json"
    "$PY" -W ignore tests/v4_prod/v4_judge.py layer2 --serial "$R/$c-serial" --cand "$R/$c-$v" --case "$c" --out "$W/l2/$c.$v.json" || true
    [[ -f "$W/l2/$c.$v.json" ]] || rc=1
  done; done
  for v in serial fma; do                       # forced 18 (publication contract) alongside the free stop
    rm -f -- "$W/l2_forced_haringvliet01.$v.json"
    "$PY" -W ignore tests/v4_prod/v4_judge.py layer2 --serial "$R/haringvliet01-serial-forced" --cand "$R/haringvliet01-$v-forced" --case haringvliet01 \
      --forced 18 --no-f1 --out "$W/l2_forced_haringvliet01.$v.json" || true
    [[ -f "$W/l2_forced_haringvliet01.$v.json" ]] || rc=1
  done
  return $rc
}
rotjob() {  # rotjob <cpu> <runs dir> <plan line> [VAR=value ...]: one rotation run (tests/v4_prod/v4_rot.py plan), sealed on success
  local cpu="$1" RR="$2" n c deck dsha fi np st; read -r n c deck dsha fi np st <<< "$3"; shift 3
  local d="$RR/$n"
  runok "$d" && return 0
  rm -rf -- "$d"; rm -f -- "$d.seal.json"
  local ev=( SWG_CPUS="$cpu" V4_STRIP_BLOCK=0 )
  [[ "$deck" != - ]] && ev+=( V4_DECK="$ROOT/$deck" V4_DECK_SHA256="$dsha" )
  [[ "$fi" != 0 ]] && ev+=( V4_FORCE_REPLACE_NUM=1 V4_FORCE_ITERS="$fi" V4_FORCE_NPNTS="$np" V4_FORCE_STOPC="${st//_/ }" )
  env "${ev[@]}" "$@" tests/v4_prod/run_anchor.sh "$c" "${n##*-}" "$d" > "$d.log" 2>&1 || true
  runseal "$d" >> "$d.log" 2>&1 || true
  runok "$d" || { echo "[gate-v4] rotation run $d failed"; return 1; }
}
do_rotation() {   # lane m1b-f1-v4-ratify: 90 / 180 deg rotation decks (full physics + linear family), serial32 control + twin
  mkdir -p "$W/rot"
  "$PY" tests/v4_prod/v4_rot.py gen --check || return 1           # committed decks == generator output, references adopted
  local j0 j1; j0=$("$PY" tests/v4_prod/v4_rot.py plan --variant serial) || return 1; j1=$("$PY" tests/v4_prod/v4_rot.py plan --variant "$TWIN") || return 1
  ( r=0; while read -r ln; do rotjob "$C0" "$R" "$ln" || r=1; done <<< "$j0"; exit $r ) & local p0=$!
  ( r=0; while read -r ln; do rotjob "$C1" "$R" "$ln" || r=1; done <<< "$j1"; exit $r ) & local p1=$!
  local r0=0 r1=0; wait $p0 || r0=1; wait $p1 || r1=1; (( r0 == 0 && r1 == 0 )) || return 1
  local rc=0
  for v in serial "$TWIN"; do
    rm -f -- "$W/rot/$v.json"
    "$PY" -W ignore tests/v4_prod/v4_rot.py judge --runs "$R" --variant "$v" --serial-runs "$R" --out "$W/rot/$v.json" || true
    [[ -f "$W/rot/$v.json" ]] || rc=1
  done
  return $rc
}
do_scene() {
  local S="$W/scene"
  ( SWG_CPUS=$C0 "$PY" tests/v4_prod/v4_scene.py run --variant serial --work "$S" ) & local p0=$!
  ( SWG_CPUS=$C1 "$PY" tests/v4_prod/v4_scene.py run --variant ref64 --work "$S" ) & local p1=$!
  local r0=0 r1=0; wait $p0 || r0=1; wait $p1 || r1=1; (( r0 == 0 && r1 == 0 )) || return 1
  SWG_CPUS=$SWG_CPUS "$PY" tests/v4_prod/v4_scene.py run --variant fma --work "$S" || return 1
  for v in serial fma; do
    "$PY" -W ignore tests/v4_prod/v4_scene.py measure --work "$S" --out "$W/scene.json" --cand "$v" --depth-run "$R/m1b_roi_surfspot_a-serial" || return 1
    ks=$("$PY" tests/v4_prod/v4_scene.py select --scene "$W/scene.json" --cand "$v")
    SWG_CPUS=$C0 "$PY" tests/v4_prod/v4_scene.py run --variant "$v" --work "$S" --keys "$ks" --cold || return 1
  done
  rm -f -- "$W/scene.json"                     # the final measure includes every variant's cold re-score (grid-keyed ROI)
  "$PY" -W ignore tests/v4_prod/v4_scene.py measure --work "$S" --out "$W/scene.json" --cand serial --depth-run "$R/m1b_roi_surfspot_a-serial"
}
do_layer3() {
  local rc=0
  for v in serial fma; do
    rm -f -- "$W/l3/$v.json"
    "$PY" -W ignore tests/v4_prod/v4_judge.py layer3 --scene "$W/scene.json" --cand-variant "$v" --out "$W/l3/$v.json" || true
    [[ -f "$W/l3/$v.json" ]] || rc=1
  done
  return $rc
}
do_mutants() { rm -f -- "$W/mutants.json"; "$PY" -W ignore tests/v4_prod/v4_mutants.py --work "$W" --out "$W/mutants.json"; }
do_selftest() {   # the scorer control runs on a hard-linked COPY with a synthetic selftest receipt (nothing provisional in W)
  rm -f -- "$W/judge_selftest.json"
  "$PY" -W ignore tests/v4_prod/test_v4_judge.py --work "$W" --out "$W/judge_selftest.json" --commit "$COMMIT" --mode "$CMODE" --twin "$TWIN" --exe ""
}
step oracles do_oracles
step anchors do_anchors
step cache do_cache
step layer2_runs do_layer2_runs
step layer1 do_layer1
step layer2 do_layer2
step rotation do_rotation
step scene do_scene
step layer3 do_layer3
step mutants do_mutants
step selftest do_selftest
WALL=$(( $(date +%s) - T0 ))
rc=0
"$PY" tests/v4_prod/v4_score.py --work "$W" --mode "$CMODE" --commit "$COMMIT" --dirty "$DIRTY" --gpu-commands "$GPU_COMMANDS" \
  --twin "$TWIN" --exe "" --wall "$WALL" --out "$W/gate.json" || rc=$?
OUTD="$(dirname "${SWG_GATE_ROOT:-$SWG_DATA/m1b-v4-prod/gate}")"
if [[ $MODE == gpu ]]; then
  [[ -f "$W/gate.json" ]] && cp -- "$W/gate.json" "$OUTD/gate_cpu_chain.json"
  source tests/v4_prod/gpu_chain.sh                            # defines gpu_chain (W/gpu/, its receipts and W/gpu/gate.json)
  rc=0; gpu_chain || rc=$?
fi
# hygiene: bulk run / scene directories go (exact paths), evidence stays
# (SWG_V4_KEEP_RUNS=1 keeps the runs of a PASSed --cpu-only gate so that --mode gpu of the same commit resumes its CPU chain)
if [[ ( $rc == 0 || "${SWG_V4_KEEP:-0}" != 1 ) && ! ( $MODE == cpu-selfcheck && "${SWG_V4_KEEP_RUNS:-0}" == 1 ) ]]; then
  rm -rf -- "$W/runs" "$W/scene"
  rm -rf -- "$ROOT/oracle/build/serial" "$ROOT/oracle/build/ref64" "$ROOT/oracle/build/fma"
  [[ $MODE == gpu ]] && gpu_hygiene
fi
mkdir -p "$OUTD"
if [[ $MODE == gpu ]]; then
  if [[ -f "$W/gpu/gate.json" ]]; then cp -- "$W/gpu/gate.json" "$OUTD/gate_gpu.json"; else rc=1; echo "[gate-v4] no gpu/gate.json written"; fi
elif [[ -f "$W/gate.json" ]]; then cp -- "$W/gate.json" "$OUTD/gate.json"; else rc=1; echo "[gate-v4] no gate.json written"; fi
du -sh "$W" | sed 's/^/[gate-v4] retained /'
exit $rc
