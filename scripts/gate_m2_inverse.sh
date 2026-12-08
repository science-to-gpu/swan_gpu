#!/usr/bin/env bash
# Pre-registered gate of lane m2-inverse-engine (ADR-0005 §§2.1-2.5, docs/CANAIRY_WAVES_HANDOFF.md §5, ledger L0161):
# the persistent inverse-batch engine src/batch (swg_batch_* C ABI, libswg_batch.so), GPU update_bathymetry with
# rewetting, groups G = 1 .. B, ICOND = 4 warm / reset-from starts, nest-boundary ingestion, zero-copy ROI, and the
# Python front end python/swg_batch/engine.py.  Reference = pristine serial SWAN 41.51 (cmake/oracle_pin.txt).
#
# Usage (from a detached clean checkout at the commit under test):
#   scripts/gate_m2_inverse.sh [--out <gate.json>] [--work <dir>] [--allow-dirty]
#
# Steps (resumable: a finished step leaves $WORK/done/<step>):
#   S0  clean checkout, pinned serial oracle
#   S1  builds: cpu (hosted front end swangpu, batch_tool, DSOs), cpu-asan (batch_unit, DSOs), cuda (batch_unit,
#       batch_tool, batch_tool_val, DSOs)
#   S2  static: libswg_batch.so exports exactly the SWG_BATCH_API list, no PTX, an sm cubin per arch, no ptxas spill /
#       local-memory warning in the batch compiles, every device function STACK 0 / LOCAL 0, no libstdc++ dependency,
#       release objects without mutant arms (batch_unit: mutant -> E_UNSUPPORTED)
#   S3  oracle (tests/batch/gate_m2.py): 65 bathymetry/parameter variants of tests/cases/m1b_surf (shoreline shifts,
#       island, lagoon, exact-DEPMIN cells, SET LEVEL, gamma/alpha/cfjon), INIT HOTSTART warm/reset cases, a VARIABLE
#       W-boundary deck; capsules of the base deck and the boundary deck (hosted front end)
#   S4  batch_unit cpu-asan + cuda (incl. U0: device bathy_sinhf == host on 2.2e9 floats), sinhf_exhaustive (host
#       bathy_sinhf == glibc sinhf)
#   S5  engine vs oracle: B = 1 / 8 / 65 (G = B, G = 2, device BOTLEV), warm / reset / history, boundary ingestion,
#       cpu and cuda: AC2 == hotfile bitwise, 12 ROI quantities == BLOCK .mat bitwise, iterations and the accuracy log
#       == SWAN's PRINT; update_bathymetry tables of 12 groups (host and device BOTLEV) == the cold capsule of each
#       variant deck: DEP2 == SWAN's COMPDA(:,JDP2), wet mask, KWAVE, CGO, SINH2, SBOT, SWPSEL/SWOMPU task state
#   S6  mutants (batch_tool_val): control passes, >= 6 of 7 killed (rc 0 + completed comparison with differences)
#   S7  Python (tests/batch/test_engine.py): cpu-asan (ASan + UBSan preloaded) and cuda
#   S8  Tenerife profiles (tests/batch/profiles.py): exact tiling at 11 / 32 GiB, FIX-WD-5 B = 64 latency + oracle,
#       MEDA / PORI multi-tile == single-tile
#   S9  scorer selftest (every Block-3 Pass-1 scorer probe must FAIL on a copy of the evidence; .done discipline),
#       gate.json (gate_m2.py score), oracle data deleted, disk check
set -euo pipefail
export LC_ALL=C

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/scripts/host.sh"

OUT_JSON="$SWG_DATA/m2-inverse-engine/gate.json"
WORK="$SWG_DATA/m2-inverse-engine/gate_work"
ALLOW_DIRTY=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --out) OUT_JSON="$2"; shift 2 ;;
    --work) WORK="$2"; shift 2 ;;
    --allow-dirty) ALLOW_DIRTY=1; shift ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done
mkdir -p "$(dirname "$OUT_JSON")" "$WORK/done" "$WORK/res"
RES="$WORK/res"
NJ="$(echo "$SWG_CPUS" | awk -F, '{print (NF < 2 ? NF : 2)}')"
RUN=(nice -n 19 taskset -c "$SWG_CPUS")
RUN1=(nice -n 19 taskset -c "${SWG_CPUS_TIMING%%,*}")
GPU=("$ROOT/scripts/gpu_run.sh" --label m2-inverse-engine)
PY="$ROOT/tests/batch/gate_m2.py"
done_step() { [[ -f "$WORK/done/$1" ]] && grep -qxE 'ok [0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9:]{8}Z' "$WORK/done/$1"; }
mark() { echo "ok $(date -u +%FT%TZ)" > "$WORK/done/$1"; }  # only ever called after the step passed
T0=$(date +%s)

COMMIT="$(git -C "$ROOT" rev-parse HEAD)"
DIRTY="$(git -C "$ROOT" status --porcelain --untracked-files=normal | grep -cv '^?? external$' || true)"
echo "=== [m2-inverse gate] commit=$COMMIT dirty=$DIRTY cpus=$SWG_CPUS jobs=$NJ arch=$SWG_CUDA_ARCH work=$WORK ==="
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
  [[ -x "$ROOT/oracle/build/serial/swan.exe" ]] || "${RUN[@]}" "$ROOT/scripts/build_oracle.sh" serial > "$RES/oracle_serial.log"
  got="$(sha256sum "$ROOT/oracle/build/serial/swan.exe" | awk '{print $1}')"
  [[ "$got" == "$PIN" ]] || { echo "serial oracle sha256 $got != pin $PIN" >&2; exit 1; }
  mark S0
fi
echo "[S0] oracle serial $PIN"

# ---- S1 builds -------------------------------------------------------------------------------------------------
build() {  # build <preset> <host ON|OFF> <targets...>
  local p="$1" h="$2"; shift 2
  cmake --preset "$p" -DSWG_BUILD_HOST="$h" > "$RES/build_$p.log" 2>&1
  "${RUN[@]}" cmake --build "$ROOT/build/$p" -j "$NJ" --target "$@" >> "$RES/build_$p.log" 2>&1 ||
    { tail -40 "$RES/build_$p.log" >&2; echo "build $p failed" >&2; exit 1; }
}
if ! done_step S1; then
  build cpu ON swangpu batch_tool batch_unit sinhf_exhaustive swg_batch swg_roi
  build cpu-asan OFF batch_unit swg_batch swg_roi
  build cuda OFF batch_unit batch_tool batch_tool_val swg_batch swg_roi
  mark S1
fi
CPU="$ROOT/build/cpu"; ASAN="$ROOT/build/cpu-asan"; CUDA="$ROOT/build/cuda"
echo "[S1] builds cpu + cpu-asan + cuda OK"

# ---- S2 static -------------------------------------------------------------------------------------------------
if ! done_step S2; then
  DSO="$CUDA/libswg_batch.so"
  cuobjdump -res-usage "$DSO" > "$RES/res_usage.txt"
  nk="$(grep -c 'Function ' "$RES/res_usage.txt" || true)"
  nres="$(grep -A1 'Function ' "$RES/res_usage.txt" | grep -c 'STACK:[0-9]* SHARED:[0-9]* LOCAL:[0-9]*' || true)"
  bad="$(grep -A1 'Function ' "$RES/res_usage.txt" | grep -o 'STACK:[0-9]* SHARED:[0-9]* LOCAL:[0-9]*' |
         grep -vc 'STACK:0 SHARED:[0-9]* LOCAL:0' || true)"
  nbk="$(grep -c 'Function .*b_[a-z_0-9]*_kernel' "$RES/res_usage.txt" || true)"
  [[ "$nk" -gt 0 && "$nres" == "$nk" && "$nbk" -ge 8 ]] || { echo "res-usage: $nk functions, $nres with usage, $nbk batch kernels" >&2; exit 1; }
  grep -q 'batch_cuda.cu' "$RES/build_cuda.log" || { echo "build_cuda.log does not show the batch_cuda.cu compile" >&2; exit 1; }
  nz_spills="$(grep -ciE 'spill|local memory|lmem' "$RES/build_cuda.log" || true)"
  ptx="$(cuobjdump -lptx "$DSO" 2>&1 | grep -c '^PTX file' || true)"
  cuobjdump -lelf "$DSO" > "$RES/elf.txt"
  for a in $(echo "$SWG_CUDA_ARCH" | tr ';' ' '); do
    grep -q "sm_$a" "$RES/elf.txt" || { echo "no sm_$a cubin" >&2; exit 1; }
  done
  ncubin="$(grep -c 'ELF file' "$RES/elf.txt" || true)"
  sed -n 's/^SWG_BATCH_API [^(]*[^a-z_0-9]\(swg_[a-z_0-9]*\)(.*/\1/p' "$ROOT/src/batch/batch_capi.h" | sort > "$RES/abi_expected.txt"
  nm -D --defined-only "$DSO" | awk '$2 ~ /^[TtWwDdBbRrVvi]$/ {print $3}' | sort > "$RES/abi_exported.txt"
  abi_diff=0; diff "$RES/abi_expected.txt" "$RES/abi_exported.txt" > "$RES/abi_diff.txt" || abi_diff=1
  nabi="$(wc -l < "$RES/abi_expected.txt")"
  ldd "$DSO" > "$RES/ldd.txt"
  stdcxx=0; grep -q 'libstdc++' "$RES/ldd.txt" && stdcxx=1
  printf '{"device_functions": %d, "batch_kernels": %d, "stack_local_nonzero": %d, "nonzero_spills": %d, "ptx_files": %d, "cubins": %d, "arch": "%s", "abi_symbols": %d, "abi_mismatch": %d, "libstdcxx_dependency": %d}\n' \
    "$nk" "$nbk" "$bad" "$nz_spills" "$ptx" "$ncubin" "$SWG_CUDA_ARCH" "$nabi" "$abi_diff" "$stdcxx" > "$RES/static.json"
  mark S2
fi
echo "[S2] static $(cat "$RES/static.json")"

# ---- S3 oracle -------------------------------------------------------------------------------------------------
for wave in A W1 B W2; do
  if ! done_step "S3_$wave"; then
    "${RUN[@]}" python3 "$PY" oracle "$WORK" "$wave" --jobs "$NJ" > "$RES/oracle_$wave.log" 2>&1 ||
      { tail -20 "$RES/oracle_$wave.log" >&2; echo "oracle wave $wave failed" >&2; exit 1; }
    mark "S3_$wave"
  fi
done
TABLE_CASES="$(python3 -c "import sys; sys.path.insert(0, '$ROOT/tests/batch'); import gate_m2; print(' '.join(gate_m2.TABLE_CASES))")"
for c in v00 bnd_var $TABLE_CASES; do
  if ! done_step "S3_cap_$c"; then
    python3 "$PY" capsule "$WORK" "$c" "$CPU/host/swangpu" > "$RES/capsule_$c.log" 2>&1 ||
      { tail -20 "$RES/capsule_$c.log" >&2; echo "capsule $c failed" >&2; exit 1; }
    mark "S3_cap_$c"
  fi
done
python3 "$PY" plans "$WORK" > "$RES/plans.txt"
CAP="$WORK/cap/v00.0001.swgc"
echo "[S3] oracle $(ls "$WORK/oracle"/*.json | wc -l) cases, capsules OK"

# ---- S4 unit ---------------------------------------------------------------------------------------------------
NOASLR=(setarch "$(uname -m)" -R)   # ASan under Linux 7 high-entropy ASLR (FINDINGS E22)
if ! done_step S4; then
  ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
    "${RUN1[@]}" "${NOASLR[@]}" "$ASAN/batch_unit" --cpu-only --capsule "$CAP" --json "$RES/unit_asan.json" > "$RES/unit_asan.log" 2>&1 ||
    { tail -30 "$RES/unit_asan.log" >&2; echo "batch_unit (cpu-asan) failed" >&2; exit 1; }
  "${GPU[@]}" --timeout 1800 -- "${RUN1[@]}" "$CUDA/batch_unit" --sinh-device --capsule "$CAP" --json "$RES/unit_cuda.json" \
    > "$RES/unit_cuda.log" 2>&1 || { tail -30 "$RES/unit_cuda.log" >&2; echo "batch_unit (cuda) failed" >&2; exit 1; }
  "${RUN1[@]}" "$CPU/sinhf_exhaustive" --json "$RES/sinhf.json" > "$RES/sinhf.log" 2>&1 ||
    { tail -10 "$RES/sinhf.log" >&2; echo "sinhf_exhaustive failed" >&2; exit 1; }
  mark S4
fi
echo "[S4] batch_unit cpu-asan + cuda, sinhf_exhaustive PASS"

# ---- S5 engine vs oracle -------------------------------------------------------------------------------------
# tool <run> <exe> [extra args]: run-scoped JSON / log / rc, then the check. Returns 0 only when batch_tool exited 0
# AND the check completed (check JSON written); TOOL_CHECK_RC = the check's exit code (0 = PASS; a killed mutant
# FAILs its check). Callers mark the step done only on success (never after a non-zero rc: a resumed gate reruns it).
TOOL_CHECK_RC=1
tool() {
  local run="$1" exe="$2"; shift 2
  TOOL_CHECK_RC=1
  local be capn g; read -r be capn g < <(python3 -c "import sys;sys.path.insert(0,'$ROOT/tests/batch');import gate_m2 as G;m=G.load_strict('$WORK/plans/index.json')['runs']['${run%@*}'];print(m['backend'],m['capacity'],m['groups'])")
  rm -f "$RES/tool_$run.json" "$RES/tool_$run.log" "$RES/tool_$run.rc" "$RES/check_$run.json"
  local args=(--capsule "$CAP" --plan "$WORK/plans/${run%@*}.json" --out "$RES/tool_$run.json" --backend "$be" --capacity "$capn" --groups "$g" "$@")
  local rc=0
  if [[ "$be" == cuda ]]; then "${GPU[@]}" --timeout 1800 -- "${RUN1[@]}" "$exe" "${args[@]}" > "$RES/tool_$run.log" 2>&1 || rc=$?
  else "${RUN1[@]}" "$exe" "${args[@]}" > "$RES/tool_$run.log" 2>&1 || rc=$?; fi
  echo "$rc" > "$RES/tool_$run.rc"
  [[ "$rc" == 0 ]] || { echo "[S5/S6] $run: batch_tool rc $rc (step not marked)" >&2; return 1; }
  local crc=0
  python3 "$PY" check "$WORK" "$run" >> "$RES/checks.log" 2>&1 || crc=$?
  TOOL_CHECK_RC=$crc
  [[ -s "$RES/check_$run.json" ]] || { echo "[S5/S6] $run: check did not complete (rc $crc)" >&2; return 1; }
  return 0
}
RUNS_CPU=(b1_cpu b8_cpu warm_cpu bnd_cpu tables_cpu)
RUNS_CUDA=(b1_cuda b1base_cuda b8_cuda b8g2_cuda b65_cuda warm_cuda bnd_cuda tables_cuda)
for r in "${RUNS_CPU[@]}" "${RUNS_CUDA[@]}"; do
  done_step "S5_$r" && continue
  exe="$CPU/batch_tool"; [[ "$r" == *_cuda ]] && exe="$CUDA/batch_tool"
  if tool "$r" "$exe" && [[ "$TOOL_CHECK_RC" == 0 ]]; then mark "S5_$r"; else echo "[S5] $r FAILED (not marked; scored as a failure)" >&2; fi
done
grep '^\[gate_m2\] check' "$RES/checks.log" | grep -v '@' || true

# ---- S6 mutants ------------------------------------------------------------------------------------------------
declare -A MRUN=([0]=b1_cuda [1]=b1_cuda [2]=b8_cuda [3]=b1_cuda [4]=warm_cuda [5]=b8_cuda [6]=b1_cuda [7]=bnd_cuda)
for m in 0 1 2 3 4 5 6 7; do
  done_step "S6_m$m" && continue
  # a mutant run is complete when batch_tool exited 0 and its check ran (the kill is scored by gate_m2.py score)
  if tool "${MRUN[$m]}@m$m" "$CUDA/batch_tool_val" --mutant "$m"; then mark "S6_m$m"; else echo "[S6] m$m run FAILED (not marked)" >&2; fi
done
grep '@m' "$RES/checks.log" || true

# ---- S7 python -------------------------------------------------------------------------------------------------
if ! done_step S7_asan; then
  LIBASAN="$(g++ -print-file-name=libasan.so)"; LIBUBSAN="$(g++ -print-file-name=libubsan.so)"
  rm -f "$RES/py_asan.json"
  SWG_BATCH_LIB="$ASAN/libswg_batch.so" SWG_ROI_LIB="$ASAN/libswg_roi.so" LD_PRELOAD="$LIBASAN:$LIBUBSAN" \
    ASAN_OPTIONS=detect_leaks=0:abort_on_error=1 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
    "${RUN1[@]}" "${NOASLR[@]}" python3 "$ROOT/tests/batch/test_engine.py" "$WORK" "$RES/py_asan.json" > "$RES/py_asan.log" 2>&1 ||
    { tail -30 "$RES/py_asan.log" >&2; echo "test_engine (cpu-asan) failed" >&2; exit 1; }
  mark S7_asan
fi
if ! done_step S7_cuda; then
  rm -f "$RES/py_cuda.json"
  SWG_BATCH_LIB="$CUDA/libswg_batch.so" SWG_ROI_LIB="$CUDA/libswg_roi.so" "${GPU[@]}" --timeout 3600 -- "${RUN[@]}" \
    python3 "$ROOT/tests/batch/test_engine.py" "$WORK" "$RES/py_cuda.json" --cuda > "$RES/py_cuda.log" 2>&1 ||
    { tail -30 "$RES/py_cuda.log" >&2; echo "test_engine (cuda) failed" >&2; exit 1; }
  mark S7_cuda
fi
echo "[S7] $(tail -1 "$RES/py_asan.log") | $(tail -1 "$RES/py_cuda.log")"

# ---- S8 profiles -----------------------------------------------------------------------------------------------
if ! done_step S8; then
  rm -f "$RES/profiles.json" "$RES/profiles.log"
  # CPU-only prep (capsules + FIX-WD-5 oracle hotfiles) outside the GPU lock; resumable per file
  "${RUN[@]}" python3 "$ROOT/tests/batch/profiles.py" prep "$WORK" "$CPU/host/swangpu" > "$RES/profiles_prep.log" 2>&1 ||
    { tail -30 "$RES/profiles_prep.log" >&2; echo "profiles prep failed" >&2; exit 1; }
  SWG_BATCH_LIB="$CUDA/libswg_batch.so" SWG_ROI_LIB="$CUDA/libswg_roi.so" "${GPU[@]}" --timeout 7200 -- "${RUN[@]}" \
    python3 "$ROOT/tests/batch/profiles.py" run "$WORK" "$RES/profiles.json" > "$RES/profiles.log" 2>&1 ||
    { tail -30 "$RES/profiles.log" >&2; echo "profiles failed" >&2; exit 1; }
  rm -f "$WORK/prof_prep.json"
  mark S8
fi
grep '^\[profiles\]' "$RES/profiles.log" || true

# ---- S9 score --------------------------------------------------------------------------------------------------
echo "$(( $(date +%s) - T0 ))" > "$RES/wall_s"
rm -f "$RES/scorer_selftest.json"
python3 "$PY" scorer-selftest "$WORK" "$RES/scorer_selftest.json" "$ROOT/scripts/gate_m2_inverse.sh" > "$RES/scorer_selftest.log" 2>&1 ||
  { tail -20 "$RES/scorer_selftest.log" >&2; echo "[S9] scorer selftest FAILED (scored)" >&2; }
rc=0
python3 "$PY" score "$WORK" "$OUT_JSON" || rc=$?
# oracle data and capsules are regenerable: delete by exact path (the evidence stays in res/)
for d in oracle cap roi run plans; do [[ -d "$WORK/$d" ]] && rm -r -- "${WORK:?}/$d"; done
"$ROOT/scripts/agent/disk_check.sh" || echo "[S9] disk_check reported a violation (see above)" >&2
echo "=== [m2-inverse gate] gate.json -> $OUT_JSON (rc=$rc) ==="
exit "$rc"
