#!/usr/bin/env bash
# Pre-registered gate of lane m2-roi-extract (ADR-0005 §2.4, docs/CANAIRY_WAVES_HANDOFF.md §5, ledger L0119/L0140):
# swanout1-exact direct-VRAM ROI extractor (src/roi), its C ABI and the Python front end (python/swg_batch).
#
# Usage (from a detached clean checkout, e.g. $SWG_WT/m2-roi-extract-gate at the commit under test):
#   scripts/gate_m2_roi.sh [--out <gate.json>] [--work <dir>] [--allow-dirty]
#
# Steps (resumable: a finished step leaves $WORK/done/<step>; rerun continues after the last finished step):
#   S0  clean checkout; pinned serial oracle (sha256 = cmake/oracle_pin.txt) + instrumented oracle
#   S1  builds: cpu-asan (ASan+UBSan cpu backend) and cuda (sm cubins for $SWG_CUDA_ARCH) of swg_roi/roi_unit/roi_oracle/roi_bench
#   S2  static: every roi_kernel STACK 0 / LOCAL 0, no ptxas spill warning, no PTX in the DSO, one cubin per arch,
#       the DSO exports exactly the SWG_ROI_API functions of src/roi/roi_capi.h
#   S3  roi_unit: cpu-asan (--cpu-only) and cuda (atan2f_cr == glibc on host and device, refusals, tiler, cpu == cuda)
#   S4  per fixture (generate -> check -> delete, small decks first): tests/roi/mkfixture.py runs the pristine serial
#       SWAN 41.51 and the inst oracle; roi_oracle cpu-asan (O1 cpu == SWAN bitwise, O2 batch == singles, O3 layouts,
#       O4 sparse) and roi_oracle cuda --batch 64 (C1 B=1 == cpu, C2 batch == singles == cpu, C3 counters)
#   S5  mutants (tests/roi/mutants.py, >= 5 killed incl. the required list, unmutated control passes) and the Python
#       tests (tests/roi/test_python.py --cuda) on the small fixtures, before they are deleted
#   S6  roi_bench: B=1 / B=64 latency of the Tenerife profiles FIX-WD-5 / TNF-MART-5 / TNF-MEDA-10, 0 bytes file I/O
#   S7  gate.json (tests/roi/gate_score.py) + disk check
set -euo pipefail
export LC_ALL=C

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/scripts/host.sh"

OUT_JSON="$SWG_DATA/m2-roi-extract/gate.json"
WORK="$SWG_DATA/m2-roi-extract/gate_work"
ALLOW_DIRTY=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --out) OUT_JSON="$2"; shift 2 ;;
    --work) WORK="$2"; shift 2 ;;
    --allow-dirty) ALLOW_DIRTY=1; shift ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done
mkdir -p "$(dirname "$OUT_JSON")" "$WORK/done" "$WORK/res" "$WORK/fx"
RES="$WORK/res"
FX="$WORK/fx"
NJ="$(echo "$SWG_CPUS" | awk -F, '{print (NF < 2 ? NF : 2)}')"
RUN=(nice -n 19 taskset -c "$SWG_CPUS")
RUN1=(nice -n 19 taskset -c "${SWG_CPUS_TIMING%%,*}")
GPU=("$ROOT/scripts/gpu_run.sh" --label m2-roi-extract)
done_step() { [[ -e "$WORK/done/$1" ]]; }
mark() { date -u +%FT%TZ > "$WORK/done/$1"; }

COMMIT="$(git -C "$ROOT" rev-parse HEAD)"
DIRTY="$(git -C "$ROOT" status --porcelain --untracked-files=normal | grep -cv '^?? external$' || true)"
echo "=== [m2-roi gate] commit=$COMMIT dirty=$DIRTY cpus=$SWG_CPUS jobs=$NJ arch=$SWG_CUDA_ARCH work=$WORK ==="
if [[ "$DIRTY" != 0 && "$ALLOW_DIRTY" != 1 ]]; then
  git -C "$ROOT" status --porcelain >&2
  echo "gate must run on a clean checkout (or --allow-dirty for a dev run; recorded in gate.json)" >&2; exit 1
fi
if [[ -e "$WORK/commit" && "$(cat "$WORK/commit")" != "$COMMIT" ]]; then
  echo "$WORK belongs to commit $(cat "$WORK/commit"): remove it or use --work" >&2; exit 1
fi
echo "$COMMIT" > "$WORK/commit"
echo "$DIRTY" > "$WORK/dirty"

# ---- S0 oracle -------------------------------------------------------------------------------------------------
if [[ ! -e "$ROOT/external" ]]; then
  if [[ -d "$SWG_ROOT_MAIN/external" ]]; then ln -s "$SWG_ROOT_MAIN/external" "$ROOT/external"; else "$ROOT/scripts/fetch_swan.sh"; fi
fi
PIN="$(awk '/^exe_sha256: /{print $2}' "$ROOT/cmake/oracle_pin.txt")"
[[ -n "$PIN" ]] || { echo "no exe_sha256 in cmake/oracle_pin.txt" >&2; exit 1; }
if ! done_step S0; then
  for v in serial inst; do
    [[ -x "$ROOT/oracle/build/$v/swan.exe" ]] || "${RUN[@]}" "$ROOT/scripts/build_oracle.sh" "$v" > "$RES/oracle_$v.log"
  done
  got="$(sha256sum "$ROOT/oracle/build/serial/swan.exe" | awk '{print $1}')"
  [[ "$got" == "$PIN" ]] || { echo "serial oracle sha256 $got != pin $PIN" >&2; exit 1; }
  sha256sum "$ROOT/oracle/build/inst/swan.exe" | awk '{print $1}' > "$RES/inst_sha256"
  mark S0
fi
echo "[S0] oracle serial $PIN, inst $(cat "$RES/inst_sha256")"

# ---- S1 builds -------------------------------------------------------------------------------------------------
build() {  # build <preset> <targets...>
  local p="$1"; shift
  cmake --preset "$p" -DSWG_BUILD_HOST=OFF > "$RES/build_$p.log" 2>&1
  "${RUN[@]}" cmake --build "$ROOT/build/$p" -j "$NJ" --target "$@" >> "$RES/build_$p.log" 2>&1 ||
    { tail -40 "$RES/build_$p.log" >&2; echo "build $p failed" >&2; exit 1; }
}
if ! done_step S1; then
  build cpu-asan swg_roi roi_unit roi_oracle
  build cuda swg_roi roi_unit roi_oracle roi_bench
  mark S1
fi
ASAN="$ROOT/build/cpu-asan"
CUDA="$ROOT/build/cuda"
echo "[S1] builds cpu-asan + cuda OK"

# ---- S2 static -------------------------------------------------------------------------------------------------
if ! done_step S2; then
  DSO="$CUDA/libswg_roi.so"
  cuobjdump -res-usage "$DSO" > "$RES/res_usage.txt"
  # every device function of the DSO (roi_kernel<1|2|4>, sparse, counter, atan2 self-test), every arch
  nk="$(grep -c 'Function ' "$RES/res_usage.txt" || true)"
  nres="$(grep -A1 'Function ' "$RES/res_usage.txt" | grep -c 'STACK:[0-9]* SHARED:[0-9]* LOCAL:[0-9]*' || true)"
  bad="$(grep -A1 'Function ' "$RES/res_usage.txt" | grep -o 'STACK:[0-9]* SHARED:[0-9]* LOCAL:[0-9]*' |
         grep -vc 'STACK:0 SHARED:[0-9]* LOCAL:0' || true)"
  nroi="$(grep -c 'Function .*roi_kernelILi[124]EE' "$RES/res_usage.txt" || true)"
  narch="$(echo "$SWG_CUDA_ARCH" | tr ';' '\n' | grep -c .)"
  [[ "$nroi" -ge "$((3 * narch))" && "$nres" == "$nk" && "$bad" == 0 ]] ||
    { cat "$RES/res_usage.txt" >&2; echo "device stack/local not 0 ($bad of $nk functions, $nroi roi_kernels)" >&2; exit 1; }
  # roi_cuda.cu is compiled with -Xptxas=-warn-spills,-warn-lmem-usage: ptxas prints a warning for any spill / local memory
  grep -q 'roi_cuda.cu' "$RES/build_cuda.log" || { echo "build_cuda.log does not show the roi_cuda.cu compile" >&2; exit 1; }
  nz_spills="$(grep -ciE 'spill|local memory' "$RES/build_cuda.log" || true)"
  [[ "$nz_spills" == 0 ]] || { grep -iE 'spill|local memory' "$RES/build_cuda.log" >&2; echo "ptxas reports spills" >&2; exit 1; }
  ptx="$(cuobjdump -lptx "$DSO" 2>&1 | grep -c '^PTX file' || true)"
  [[ "$ptx" == 0 ]] || { echo "PTX embedded in $DSO" >&2; exit 1; }
  cuobjdump -lelf "$DSO" > "$RES/elf.txt"
  for a in $(echo "$SWG_CUDA_ARCH" | tr ';' ' '); do
    grep -q "sm_$a" "$RES/elf.txt" || { echo "no sm_$a cubin" >&2; exit 1; }
  done
  ncubin="$(grep -c 'ELF file' "$RES/elf.txt" || true)"
  sed -n 's/^SWG_ROI_API [^(]*[^a-z_0-9]\(swg_[a-z_0-9]*\)(.*/\1/p' "$ROOT/src/roi/roi_capi.h" | sort > "$RES/abi_expected.txt"
  nm -D --defined-only "$DSO" | awk '$2 ~ /^[TtWwDdBbRrVvi]$/ {print $3}' | sort > "$RES/abi_exported.txt"
  diff "$RES/abi_expected.txt" "$RES/abi_exported.txt" > "$RES/abi_diff.txt" ||
    { cat "$RES/abi_diff.txt" >&2; echo "exported symbols != SWG_ROI_API declarations" >&2; exit 1; }
  nabi="$(wc -l < "$RES/abi_expected.txt")"
  ldd "$DSO" > "$RES/ldd.txt"
  ! grep -q 'libstdc++' "$RES/ldd.txt" || { echo "libswg_roi.so depends on libstdc++ (must be static)" >&2; exit 1; }
  printf '{"device_functions": %d, "roi_kernels": %d, "stack_local_nonzero": %d, "nonzero_spills": %d, "ptx_files": %d, "cubins": %d, "arch": "%s", "abi_symbols": %d, "abi_mismatch": 0}\n' \
    "$nk" "$nroi" "$bad" "$nz_spills" "$ptx" "$ncubin" "$SWG_CUDA_ARCH" "$nabi" > "$RES/static.json"
  mark S2
fi
echo "[S2] static $(cat "$RES/static.json")"

# ---- S3 unit ---------------------------------------------------------------------------------------------------
# ASan under Linux 7 high-entropy ASLR: run without address randomisation (FINDINGS E22, harmless for ASan)
NOASLR=(setarch "$(uname -m)" -R)
if ! done_step S3; then
  ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
    "${RUN1[@]}" "${NOASLR[@]}" "$ASAN/roi_unit" --cpu-only --json "$RES/unit_asan.json" > "$RES/unit_asan.log" 2>&1 ||
    { tail -30 "$RES/unit_asan.log" >&2; echo "roi_unit (cpu-asan) failed" >&2; exit 1; }
  "${GPU[@]}" --timeout 900 -- "${RUN1[@]}" "$CUDA/roi_unit" --json "$RES/unit_cuda.json" > "$RES/unit_cuda.log" 2>&1 ||
    { tail -30 "$RES/unit_cuda.log" >&2; echo "roi_unit (cuda) failed" >&2; exit 1; }
  mark S3
fi
echo "[S3] roi_unit cpu-asan + cuda PASS"

# ---- S4/S5 fixtures --------------------------------------------------------------------------------------------
SMALL=(surfspot_a surfspot_a_inrhog surfspot_b surfspot_b_naut wcap_calm)
LARGE=(haringvliet01 canairy_parent)
fixture() {  # fixture <tag>: generate -> check (cpu-asan, cuda) ; deletion is done by the caller
  local t="$1"
  done_step "fx_$t" && return 0
  if [[ ! -e "$FX/$t/meta.txt" ]]; then
    [[ ! -e "$FX/$t" ]] || { echo "partial fixture $FX/$t: delete it by exact path and rerun" >&2; exit 1; }
    "${RUN[@]}" python3 "$ROOT/tests/roi/mkfixture.py" "$t" "$FX/$t" > "$RES/mkfixture_$t.log" 2>&1 ||
      { tail -30 "$RES/mkfixture_$t.log" >&2; echo "mkfixture $t failed" >&2; exit 1; }
    cp "$FX/$t/meta.json" "$RES/meta_$t.json"
  fi
  ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
    "${RUN1[@]}" "${NOASLR[@]}" "$ASAN/roi_oracle" "$FX/$t" "$RES/oracle_asan_$t.json" > "$RES/oracle_asan_$t.log" 2>&1 ||
    { tail -30 "$RES/oracle_asan_$t.log" >&2; echo "roi_oracle cpu-asan $t failed" >&2; exit 1; }
  "${GPU[@]}" --timeout 1800 -- "${RUN1[@]}" "$CUDA/roi_oracle" "$FX/$t" "$RES/oracle_cuda_$t.json" --cuda --batch 64 \
    > "$RES/oracle_cuda_$t.log" 2>&1 || { tail -30 "$RES/oracle_cuda_$t.log" >&2; echo "roi_oracle cuda $t failed" >&2; exit 1; }
  mark "fx_$t"
  echo "[S4] $t PASS (cpu-asan + cuda)"
}
rm_fixture() {  # exact path under $FX only
  local t="$1"
  case "$t" in surfspot_a|surfspot_a_inrhog|surfspot_b|surfspot_b_naut|wcap_calm|haringvliet01|canairy_parent) ;;
    *) echo "rm_fixture: unknown tag $t" >&2; exit 1 ;; esac
  [[ -d "$FX/$t" ]] && rm -r -- "${FX:?}/$t"
  return 0
}
for t in "${SMALL[@]}"; do fixture "$t"; done
if ! done_step S5_mutants; then
  [[ ! -e "$WORK/mut" ]] || { echo "stale $WORK/mut: delete it by exact path and rerun" >&2; exit 1; }
  "${RUN1[@]}" python3 "$ROOT/tests/roi/mutants.py" "$FX" "$WORK/mut" "$RES/mutants.json" > "$RES/mutants.log" 2>&1 ||
    { tail -30 "$RES/mutants.log" >&2; echo "mutants failed" >&2; exit 1; }
  mark S5_mutants
fi
echo "[S5] $(tail -1 "$RES/mutants.log")"
if ! done_step S5_python; then
  SWG_ROI_LIB="$CUDA/libswg_roi.so" "${GPU[@]}" --timeout 900 -- "${RUN1[@]}" python3 "$ROOT/tests/roi/test_python.py" \
    "$FX/surfspot_a" "$RES/python.json" --cuda > "$RES/python.log" 2>&1 ||
    { tail -30 "$RES/python.log" >&2; echo "test_python failed" >&2; exit 1; }
  mark S5_python
fi
echo "[S5] python PASS"
for t in "${SMALL[@]}"; do rm_fixture "$t"; done
for t in "${LARGE[@]}"; do fixture "$t"; rm_fixture "$t"; done

# ---- S6 bench --------------------------------------------------------------------------------------------------
if ! done_step S6; then
  "${GPU[@]}" --timeout 900 -- "${RUN1[@]}" "$CUDA/roi_bench" "$RES/bench.json" --reps 30 > "$RES/bench.log" 2>&1 ||
    { tail -30 "$RES/bench.log" >&2; echo "roi_bench failed" >&2; exit 1; }
  mark S6
fi
grep '^\[roi_bench\]' "$RES/bench.log" || true

# ---- S7 score --------------------------------------------------------------------------------------------------
python3 "$ROOT/tests/roi/gate_score.py" "$WORK" "$OUT_JSON"
"$ROOT/scripts/agent/disk_check.sh" || echo "[S7] disk_check reported a violation (see above)" >&2
echo "=== [m2-roi gate] gate.json -> $OUT_JSON ==="
