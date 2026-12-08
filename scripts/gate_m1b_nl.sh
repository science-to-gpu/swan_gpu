#!/usr/bin/env bash
# Gate of lane m1b-nl-triad (SWSNL2 IQUAD=2 + SWLTA ITRIAD=1 + SWDCTA ITRIAD=5, M1b Sprint 3a).
# Run from a CLEAN DETACHED worktree at the commit under test. Generate -> check -> delete per deck; resumable
# (a finished deck keeps its small step JSONs and is skipped on a rerun). Writes $OUT/gate.json.
#   V0  CPU strict (CpuExecutor serial/levels/shuffled/topo, B=1 + B=8 rot 239) and CUDA strict (levels/graph/coop/
#       queue, B=1 + B=8) vs the pinned oracle's SWG_SP_SRCPHASE=1 records: 0 bit diffs on KMESPC SMEBRK URSELL
#       BIPHAS QTL2 pt.src.triad.* pt.src.snl2.* pt.source.SWMATR(JMATR,JMATD); 0 uncovered; witnesses Ursell>=10,
#       triad Ursell>=PTRIAD(5) on and off; FAC3WW dry-point NaN only at dry points.
#   mutants (>= 4 kinds, each must be killed): DIA lambda sign, DCTA QTRI2 weight, LTA Ursell branch, BIPHAS tanhf arg.
#   prod: CPU and CUDA prod builds vs strict (differential + paired timings), ASan/UBSan (cpu-asan) V0 subset clean.
#   R1: one arena commit, 0 late requests; 0 spills (cuobjdump STACK/LOCAL of the NL kernels) and 0 PTX in the binaries.
#   VRAM: 10^6-point footprint (AC2 + QTRI2 + NL slots) for 36x32 / 36x31, ITRIAD 5 / 1 (+ 0 baseline); R1 <= 7.2 GB is a
#       DIAGNOSTIC here (manager scope decision L0149; the compliant DCTA design belongs to m1b-m1pos-integrate).
#   release isolation (L0149, ADR-0006 §4): both release DSOs (build + relocatable runtime) export exactly the swg.map C ABI
#       with zero NL/triad symbols or kernels (tests/m1b_nl/release_audit.py, positive control on nl_v0), and the
#       installed swangpu / swangpu_prod refuse both NL decks to backend=fortran with output byte-identical to serial.
# Fail-closed (r1): every step deletes its old evidence before it runs, records its rc, and gate_summary.py rejects
# missing/empty/invalid evidence; <case>.done holds the (commit, deck, tool, oracle) binding. r2: <case>.done is written
# ONLY by `gate_summary.py --mark-done` after the case's fresh evidence passed every per-case check (a failed or timed-out
# producer leaves no marker), and a rerun skips a case ONLY if `--resume-decision` finds the identical binding AND the
# saved evidence still passing; otherwise the case is redone. gate_summary.py ends with a tamper self-test (control PASS,
# every tamper FAIL).
# Usage: scripts/gate_m1b_nl.sh [outdir]     (default $SWG_DATA/m1b-nl-triad/gate)
set -euo pipefail
export LC_ALL=C
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/scripts/host.sh"
OUT="${1:-$SWG_DATA/m1b-nl-triad/gate}"
case "$OUT" in "$SWG_DATA"/*) ;; *) echo "outdir must be under \$SWG_DATA" >&2; exit 2 ;; esac
mkdir -p "$OUT/steps"
CPU1="${SWG_CPUS%%,*}"
LOG="$OUT/gate.log"
say() { echo "[gate_m1b_nl] $*" | tee -a "$LOG"; }
T0=$(date +%s)
HEAD="$(git -C "$ROOT" rev-parse HEAD)"
DIRTY="$(git -C "$ROOT" status --porcelain --untracked-files=no | wc -l)"
say "commit $HEAD dirty=$DIRTY cpus=$SWG_CPUS"

# ---- builds (cpu strict+prod+host, cuda strict+prod+vram, cpu-asan) ----
build() {  # <preset> <targets...>
  local p="$1"; shift
  [[ -f "$ROOT/build/$p/build.ninja" ]] || cmake --preset "$p" >> "$OUT/build_$p.log" 2>&1
  nice -n 19 taskset -c "$SWG_CPUS" cmake --build "$ROOT/build/$p" -j 2 --target "$@" >> "$OUT/build_$p.log" 2>&1
}
build cpu nl_v0 nl_v0_prod swangpu
build cuda nl_v0 nl_v0_prod nl_vram swangpu swg_host swg_host_prod swg-replay
build cpu-asan nl_v0
say "builds ok"

# ---- static: spills and PTX ----
CUOBJ="$(dirname "$(command -v nvcc)")/cuobjdump"
for b in nl_v0 nl_v0_prod; do
  "$CUOBJ" -res-usage "$ROOT/build/cuda/$b" > "$OUT/steps/resusage_$b.txt" 2>&1 || true
  "$CUOBJ" -lptx "$ROOT/build/cuda/$b" > "$OUT/steps/ptx_$b.txt" 2>&1 || true
  "$CUOBJ" -lelf "$ROOT/build/cuda/$b" > "$OUT/steps/elf_$b.txt" 2>&1 || true
done

# ---- release isolation, static part: relocatable runtime (both DSOs + swangpu / swangpu_prod) and the DSO audit ----
RT="$OUT/rt"
[[ -d "$RT" ]] && rm -rf -- "${OUT:?}/rt"
"$ROOT/scripts/install_runtime.sh" "$ROOT/build/cuda" "$RT" >> "$LOG" 2>&1
rm -f -- "$OUT/steps/release_dso.json" "$OUT/steps/release_dso.rc"
rc=0; python3 "$ROOT/tests/m1b_nl/release_audit.py" "$ROOT" "$ROOT/build/cuda" "$OUT/steps/release_dso.json" "$RT/lib" >> "$LOG" 2>&1 || rc=$?
echo "$rc" > "$OUT/steps/release_dso.rc"; say "release DSO audit rc=$rc"

# ---- oracles (pin attested) ----
ORA="$OUT/oracle"
if [[ ! -x "$ORA/serial/swan.exe" || ! -x "$ORA/inst/swan.exe" ]]; then
  "$ROOT/tests/m1b_nl/build_oracles.sh" "$ORA" >> "$LOG" 2>&1
fi
cp "$ORA"/*.fingerprint "$OUT/steps/" 2>/dev/null || true

NLC="$ROOT/build/cpu/nl_v0"; NLCP="$ROOT/build/cpu/nl_v0_prod"; NLG="$ROOT/build/cuda/nl_v0"; NLGP="$ROOT/build/cuda/nl_v0_prod"
NLA="$ROOT/build/cpu-asan/nl_v0"
GPU() { "$ROOT/scripts/gpu_run.sh" --label m1b-nl-triad --timeout 900 -- "$@"; }
run_v0() {  # <name> <expect: pass|kill> <cmd...>   (exit 0 = equal, 1 = mismatch, 2 = setup error)
  local name="$1" expect="$2"; shift 2
  local rc=0
  rm -f -- "$OUT/steps/$name.json" "$OUT/steps/$name.rc" "$OUT/steps/$name.err"   # never score stale evidence
  "$@" --json "$OUT/steps/$name.json" > /dev/null 2> "$OUT/steps/$name.err" || rc=$?
  echo "$rc" > "$OUT/steps/$name.rc"
  if [[ "$expect" == pass && "$rc" != 0 ]] || [[ "$expect" == kill && "$rc" != 1 ]] || [[ "$rc" == 2 ]]; then say "STEP FAIL $name rc=$rc"; else say "step ok $name rc=$rc"; fi
}

for CASE in m1b_nl_triad m1b_nl_triad_lta; do
  DEC="$(python3 "$ROOT/tests/m1b_nl/gate_summary.py" --resume-decision "$ROOT" "$OUT" "$CASE" "$HEAD")" || DEC=redo
  if [[ "$DEC" == skip ]]; then say "$CASE: done earlier, identical binding and passing evidence, skipped"; continue; fi
  say "$CASE: (re)running (no marker, stale binding, or saved evidence failing)"
  rm -f -- "$OUT/steps/$CASE".*   # stale, partial or failed evidence of this case (incl. its .done): redo all of it
  W="$OUT/work_$CASE"
  # fixtures (inst SRCPHASE run + byte parity with the serial pin), capsule from the hosted cpu build
  SWG_SP_EVERY=37,1 SWG_SP_PT_ITERS=1:12 nice -n 19 "$ROOT/tests/m1b_nl/mkfixtures.sh" "$ORA" "$CASE" "$W/fx" >> "$LOG" 2>&1
  cp "$W/fx/parity.txt" "$OUT/steps/$CASE.parity.txt"
  SWG_BACKEND=cpu SWG_FALLBACK=cpu SWG_CAPSULE="$W/cap" SWG_CAPSULE_MAX=1 SWG_CPUS="$CPU1" \
    "$ROOT/tests/m1a/run_host.sh" "$ROOT/build/cpu/host/swangpu" "$CASE" "$W/host" >> "$LOG" 2>&1
  CAP="$W/cap.0001.swgc"; SP="$W/fx/inst/sp.swgsp"
  T="nice -n 19 taskset -c $CPU1"
  for o in serial levels shuffled topo; do run_v0 "$CASE.cpu.$o" pass $T "$NLC" "$CAP" "$SP" --order "$o" --seed 11; done
  run_v0 "$CASE.cpu.b8" pass $T "$NLC" "$CAP" "$SP" --order shuffled --cases 8 --rot 239 --seed 5
  run_v0 "$CASE.cuda.levels" pass GPU $T "$NLG" "$CAP" "$SP" --backend cuda --order levels --dump "$W/strict.cuda.bin"
  for e in levels graph coop queue; do run_v0 "$CASE.cuda.$e.b8" pass GPU $T "$NLG" "$CAP" "$SP" --backend cuda --order "$e" --cases 8 --rot 239; done
  # prod: CPU (host compiler, -ffp-contract=fast) and CUDA (--fmad=true) — expected to differ only by FMA contraction
  run_v0 "$CASE.cpu.prod" any $T "$NLCP" "$CAP" "$SP" --order levels --dump "$W/prod.cpu.bin"
  run_v0 "$CASE.cuda.prod" any GPU $T "$NLGP" "$CAP" "$SP" --backend cuda --order levels --dump "$W/prod.cuda.bin"
  $T "$NLC" "$CAP" "$SP" --order levels --dump "$W/strict.cpu.bin" > /dev/null
  for b in cuda cpu; do
    rc=0; python3 "$ROOT/tests/m1b_nl/proddiff.py" "$W/strict.$b.bin" "$W/prod.$b.bin" > "$OUT/steps/$CASE.proddiff.$b.json" || rc=$?
    echo "$rc" > "$OUT/steps/$CASE.proddiff.$b.rc"
  done
  # mutants
  if [[ "$CASE" == m1b_nl_triad ]]; then MUTS="1 2 4"; else MUTS="1 3 4"; fi
  for m in $MUTS; do run_v0 "$CASE.mutant$m" kill $T "$NLC" "$CAP" "$SP" --order levels --mutant "$m"; done
  # ASan + UBSan subset
  run_v0 "$CASE.asan" pass $T "$NLA" "$CAP" "$SP" --order shuffled --max-tasks 400 --cases 2 --rot 17
  # release isolation, hosted part: the installed release binaries refuse the NL deck to the Fortran path (output = serial)
  for prof in strict prod; do
    exe="$RT/bin/swangpu"; [[ "$prof" == prod ]] && exe="$RT/bin/swangpu_prod"
    n="$CASE.release.$prof"; rc=0
    GPU env SWG_BACKEND=cuda SWG_ADMIT=implemented SWG_CPUS="$CPU1" "$ROOT/tests/m1a/run_host.sh" "$exe" "$CASE" "$W/rel_$prof" >> "$LOG" 2>&1 || rc=$?
    echo "$rc" > "$OUT/steps/$n.rc"
    cp "$W/rel_$prof/swg_run.jsonl" "$OUT/steps/$n.run.jsonl" 2>/dev/null || true
    rc=0; python3 "$ROOT/tests/m1a/cmp_run.py" "$W/fx/serial" "$W/rel_$prof" --backend fortran --json "$OUT/steps/$n.cmp.json" >> "$LOG" 2>&1 || rc=$?
    echo "$rc" > "$OUT/steps/$n.cmprc"; say "release $n run rc=$(cat "$OUT/steps/$n.rc") cmp rc=$rc"
  done
  rm -rf -- "${OUT:?}/work_$CASE"
  # marker only after the case's own evidence passed (rc, mutant kills, prod diff, release refusal, parity ...)
  rc=0; python3 "$ROOT/tests/m1b_nl/gate_summary.py" --mark-done "$ROOT" "$OUT" "$CASE" "$HEAD" >> "$LOG" 2>&1 || rc=$?
  if [[ "$rc" == 0 ]]; then say "$CASE: evidence PASS, marked done"; else rm -f -- "$OUT/steps/$CASE.done"; say "CASE FAIL $CASE: evidence check rc=$rc, no marker (a rerun redoes it)"; fi
done

# ---- VRAM at 10^6 points (one arena, one cudaMalloc each) ----
for cfg in "36 32 5" "36 31 5" "36 32 1" "36 31 1" "36 32 0" "36 31 0"; do
  set -- $cfg
  n="vram_$1x$2_t$3"; rm -f -- "$OUT/steps/$n.json" "$OUT/steps/$n.rc"
  rc=0; GPU "$ROOT/build/cuda/nl_vram" 1000000 "$1" "$2" "$3" 1000 > "$OUT/steps/$n.json" 2> /dev/null || rc=$?
  echo "$rc" > "$OUT/steps/$n.rc"
done
rm -rf -- "${OUT:?}/rt"

python3 "$ROOT/tests/m1b_nl/gate_summary.py" "$OUT" "$HEAD" "$DIRTY" "$(( $(date +%s) - T0 ))"
