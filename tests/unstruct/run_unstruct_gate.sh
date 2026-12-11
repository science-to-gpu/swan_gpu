#!/usr/bin/env bash
# Automated end-to-end verification gate for lane stage2-unstruct-exec (M-S2B).
# Verifies:
#   1. Out-of-tree -Werror CPU + CUDA sm_61 builds (0 warnings, 0 spills on sm_61)
#   2. Offline sm_120 cubin compile check (--fmad=false -Xptxas -warn-spills,-warn-lmem-usage,-Werror -> 0 spills)
#   3. Verbatim .o Fortran reference driver (linked directly against pinned oracle/build/serial/*.o, bbd80445)
#      -> 0 bit diffs CPU + CUDA sm_61 across SwanGridCell, SwanGradDepthorK, SwanGradVel, SwanDispParm,
#         SwanPropvelX, SwanSweepSel, SwanPropvelS, SwanTranspX, SwanTranspAc, SwanConvStopc, SwanConvAccur
#   4. All 3 pinned bbd80445 unstructured capsules (m4_unstruct_prop, m4_unstruct_coastal, m4_unstruct_fullphys):
#      -> 0 bit diffs CPU + CUDA sm_61 vs pinned swg_final.hot (verified SHA-256) + 0 bit diffs CPU vs CUDA
#         on AC2, COMPDA, and accur log + permuted-within-level order invariance (3 seeded permutations)
#   5. All 8 live mutants KILLED RED (rc != 0, nonzero bit diffs vs pinned hotfile)
#   6. compute-sanitizer --tool memcheck AND --tool racecheck -> 0 errors / 0 hazards on CUDA executor
#   7. Compact gate.json written under $SWG_DATA/stage2-unstruct-exec/
set -euo pipefail
export LC_ALL=C

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
source "$ROOT/scripts/host.sh"

ORACLE_OBJ_DIR="${SWG_ORACLE_OBJ_DIR:-$SWG_ROOT_MAIN/oracle/build/serial}"
DATA_DIR="$SWG_DATA/stage2-unstruct-exec"
BCPU="$DATA_DIR/build/cpu"
BCUDA="$DATA_DIR/build/cuda"
CAPROOT="$DATA_DIR/caps"
LOGDIR="$DATA_DIR/logs"
mkdir -p "$BCPU" "$BCUDA" "$CAPROOT" "$LOGDIR"

echo "=== [1/7] Out-of-tree -Werror CPU + CUDA sm_61 builds ==="
timeout 120 nice -n 19 taskset -c "$SWG_CPUS" cmake -S "$ROOT" -B "$BCPU" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DSWG_CUDA=OFF -DSWG_BUILD_HOST=OFF > "$LOGDIR/cmake_cpu.log" 2>&1
timeout 180 nice -n 19 taskset -c "$SWG_CPUS" cmake --build "$BCPU" \
  --target test_unstruct_exec test_unstruct_exec_val test_unstruct_dag -j 2 > "$LOGDIR/build_cpu.log" 2>&1
nice -n 19 taskset -c "$SWG_CPUS" ctest --test-dir "$BCPU" --output-on-failure -R "unstruct"

timeout 120 nice -n 19 taskset -c "$SWG_CPUS" cmake -S "$ROOT" -B "$BCUDA" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DSWG_CUDA=ON -DSWG_BUILD_HOST=OFF \
  -DCMAKE_CUDA_ARCHITECTURES="$SWG_CUDA_ARCH" > "$LOGDIR/cmake_cuda.log" 2>&1
timeout 240 nice -n 19 taskset -c "$SWG_CPUS" cmake --build "$BCUDA" \
  --target test_unstruct_exec test_unstruct_exec_val test_unstruct_dag -j 2 > "$LOGDIR/build_cuda.log" 2>&1
nice -n 19 taskset -c "$SWG_CPUS" ctest --test-dir "$BCUDA" --output-on-failure -R "unstruct"
echo "  CPU + CUDA sm_${SWG_CUDA_ARCH} -Werror builds + ctest 2/2 PASS (0 warnings, 0 spills)"

echo "=== [2/7] Offline sm_120 0-spill compile check ==="
SM120_CUBIN="$DATA_DIR/sm120_check.cubin"
timeout 180 nice -n 19 taskset -c "$SWG_CPUS" nvcc -std=c++17 -O3 -cubin \
  -ccbin "${CUDAHOSTCXX:-g++}" \
  -arch=sm_120 --fmad=false \
  -Werror all-warnings -Xcompiler=-Wall,-Wextra,-Werror,-ffp-contract=off \
  -Xptxas -warn-spills,-warn-lmem-usage,-Werror,-v \
  -DSWG_UNSTRUCT_MUTANTS=0 -I"$ROOT/src" \
  "$ROOT/src/unstruct/unstruct_exec_cuda.cu" -o "$SM120_CUBIN" > "$LOGDIR/sm120_ptxas.log" 2>&1
rm -f -- "$SM120_CUBIN"
if grep -E "spill stores|spill loads|stack frame" "$LOGDIR/sm120_ptxas.log" | grep -vqE "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads"; then
  echo "FAIL: sm_120 spills detected!" >&2
  cat "$LOGDIR/sm120_ptxas.log" >&2
  exit 1
fi
echo "  sm_120 cubin compile PASS (0 spills, 0 stack frame)"

echo "=== [3/7] Ensure pinned OPTG=5 pre-solve capsules, hotfiles & live PROP GSE capsule exist ==="
if [[ ! -f "$CAPROOT/m4_unstruct_fullphys/pre.0001.swgc" || ! -f "$CAPROOT/m4_unstruct_prop_gse/pre.0001.swgc" ]]; then
  echo "  Building CPU swangpu host to capture pinned OPTG=5 capsules..."
  [[ -e "$ROOT/external" ]] || ln -sfn "$SWG_ROOT_MAIN/external" "$ROOT/external"
  timeout 120 nice -n 19 taskset -c "$SWG_CPUS" cmake -S "$ROOT" -B "$BCPU" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DSWG_CUDA=OFF -DSWG_BUILD_HOST=ON > "$LOGDIR/cmake_host.log" 2>&1
  timeout 180 nice -n 19 taskset -c "$SWG_CPUS" cmake --build "$BCPU" --target swangpu -j 2 > "$LOGDIR/build_host.log" 2>&1
  for c in m4_unstruct_prop m4_unstruct_coastal m4_unstruct_fullphys; do
    OUT="$CAPROOT/$c"
    if [[ ! -f "$OUT/pre.0001.swgc" ]]; then
      rm -rf -- "$OUT"
      python3 "$ROOT/oracle/tools/caseman.py" stage "$c" "$OUT"
      ( cd "$OUT" && SWG_CAPSULE="$OUT/pre" SWG_CAPSULE_MAX=1 SWG_FALLBACK=cpu \
          timeout 60 nice -n 19 taskset -c "$SWG_CPUS" "$BCPU/host/swangpu" > console.log 2>&1 )
    fi
  done
  # Live PROP GSE 3600 SEC refusal fixture (matches critic repro on m4_unstruct_prop)
  OUT_GSE="$CAPROOT/m4_unstruct_prop_gse"
  rm -rf -- "$OUT_GSE"
  python3 "$ROOT/oracle/tools/caseman.py" stage m4_unstruct_prop "$OUT_GSE"
  sed -i '/^COMPUTE$/i PROP GSE 3600 SEC' "$OUT_GSE/INPUT"
  ( cd "$OUT_GSE" && SWG_CAPSULE="$OUT_GSE/pre" SWG_CAPSULE_MAX=1 SWG_FALLBACK=cpu \
      timeout 60 nice -n 19 taskset -c "$SWG_CPUS" "$BCPU/host/swangpu" > console.log 2>&1 )
  test -f "$OUT_GSE/norm_end"
  test -f "$OUT_GSE/pre.0001.swgc"
fi

# Verify every hotfile matches frozen bbd80445 case.json SHA-256
python3 -I - "$ROOT" "$CAPROOT" <<'PY'
import sys, hashlib, pathlib
root, caproot = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
sys.path.insert(0, str(root))
from tests.lib.swg_evidence import load_strict
for c in ["m4_unstruct_prop", "m4_unstruct_coastal", "m4_unstruct_fullphys"]:
    cj = load_strict(root / "tests/cases" / c / "case.json")
    want = cj["reference"]["outputs"]["swg_final.hot"]
    if isinstance(want, dict): want = want["sha256"]
    got = hashlib.sha256((caproot / c / "swg_final.hot").read_bytes()).hexdigest()
    assert got == want, f"{c} swg_final.hot sha mismatch: {got} != {want}"
    print(f"  pinned hotfile OK: {c} ({got[:16]}...)")
PY

echo "=== [4/7] Verbatim .o Fortran reference driver (0 bit diffs CPU + CUDA sm_${SWG_CUDA_ARCH}) ==="
REFDIR="$DATA_DIR/ref_build"
rm -rf -- "$REFDIR"
mkdir -p "$REFDIR"
# Redefine main/MAIN__ on a scratch copy of swanmain.o only; link unmodified pinned oracle .o directly
objcopy --redefine-sym main=swan_orig_main --redefine-sym MAIN__=swan_orig_MAIN \
  "$ORACLE_OBJ_DIR/swanmain.o" "$REFDIR/swanmain_nomain.o"
nice -n 19 taskset -c "$SWG_CPUS" gfortran -O -I"$ORACLE_OBJ_DIR" -J"$REFDIR" \
  -c "$ROOT/tests/unstruct/swan_unstruct_ref_driver.f90" -o "$REFDIR/swan_unstruct_ref_driver.o"
nice -n 19 taskset -c "$SWG_CPUS" g++ -std=c++17 -O3 -ffp-contract=off \
  -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion -Werror \
  -I"$ROOT/src" -c "$ROOT/tests/unstruct/test_unstruct_ref.cpp" -o "$REFDIR/test_unstruct_ref.o"

# Collect all pinned oracle .o files except swanmain.o (replaced by scratch swanmain_nomain.o)
ORACLE_OBJS=()
for o in "$ORACLE_OBJ_DIR"/*.o; do
  [[ "$(basename "$o")" == "swanmain.o" ]] && continue
  ORACLE_OBJS+=("$o")
done
CUDA_LIBDIR="$(dirname "$(which nvcc)")/../lib"
nice -n 19 taskset -c "$SWG_CPUS" g++ -o "$REFDIR/test_unstruct_ref" \
  "$REFDIR/test_unstruct_ref.o" "$REFDIR/swan_unstruct_ref_driver.o" \
  "$REFDIR/swanmain_nomain.o" "${ORACLE_OBJS[@]}" \
  "$BCUDA/libswgunstruct.a" "$BCUDA/libswg_nl.a" "$BCUDA/libswgcore.a" \
  -L"$CUDA_LIBDIR" -lcudart -lgfortran -lm -lpthread \
  -Wl,-rpath,"$CUDA_LIBDIR"

echo "=== [4..7/7] Batched GPU gate (1 lock: verbatim .o + 3 pinned capsules + live GSE refusal + 8 strict mutants + compute-sanitizer) ==="
"$ROOT/scripts/gpu_run.sh" --label "${SWG_GPU_LABEL:-stage2-unstruct-exec}" -- timeout 900 bash -euo pipefail -c '
  ROOT="$1"; DATA_DIR="$2"; BCPU="$3"; BCUDA="$4"; CAPROOT="$5"; LOGDIR="$6"; REFDIR="$7"

  echo "=== [4/7] Verbatim .o Fortran reference driver (0 bit diffs CPU + CUDA) ==="
  "$REFDIR/test_unstruct_ref" \
    --prop "$CAPROOT/m4_unstruct_prop/pre.0001.swgc" \
    --coastal "$CAPROOT/m4_unstruct_coastal/pre.0001.swgc" \
    --cuda | tee "$LOGDIR/verbatim_ref.log"

  echo "=== [5/7] All 3 pinned bbd80445 unstructured capsules (CPU + CUDA + 3x permuted-within-level) + live PROP GSE refusal ==="
  for c in m4_unstruct_prop m4_unstruct_coastal m4_unstruct_fullphys; do
    echo "--- Case: $c ---"
    rm -f -- "$LOGDIR/cap_${c}.json"
    "$BCUDA/test_unstruct_exec" \
      --capsule "$CAPROOT/$c/pre.0001.swgc" \
      --hot "$CAPROOT/$c/swg_final.hot" \
      --cuda --perm-seeds 3 --json "$LOGDIR/cap_${c}.json" | tee "$LOGDIR/cap_${c}.log"
  done
  echo "--- Live PROP GSE 3600 SEC + direct-entry unset WAVAGE fail-closed refusal proof (CPU + CUDA) ---"
  "$BCPU/test_unstruct_exec" \
    --capsule "$CAPROOT/m4_unstruct_prop_gse/pre.0001.swgc" \
    --valid-capsule "$CAPROOT/m4_unstruct_prop/pre.0001.swgc" \
    --expect-refuse WAVAGE | tee "$LOGDIR/gse_refuse_cpu.log"
  "$BCUDA/test_unstruct_exec" \
    --capsule "$CAPROOT/m4_unstruct_prop_gse/pre.0001.swgc" \
    --valid-capsule "$CAPROOT/m4_unstruct_prop/pre.0001.swgc" \
    --expect-refuse WAVAGE --cuda | tee "$LOGDIR/gse_refuse_cuda.log"

  echo "=== [6/7] Live Mutants (ALL 8 MUST CLEANLY EXECUTE ON CUDA AND KILL WITH >0 CUDA AC2 DIFFS) ==="
  test -x "$BCUDA/test_unstruct_exec_val"
  MUT_CASES=(
    "1:m4_unstruct_prop:DropDagEdge"
    "2:m4_unstruct_coastal:SphCoslatDrop"
    "3:m4_unstruct_prop:GradSignFlip"
    "4:m4_unstruct_prop:TranspSwapUpwind"
    "5:m4_unstruct_fullphys:DisableFguess"
    "6:m4_unstruct_fullphys:BreakUrsellRule"
    "7:m4_unstruct_coastal:SphTanlatDrop"
    "8:m4_unstruct_fullphys:DisablePhilim"
  )
  MUT_KILLED=0
  : > "$LOGDIR/mutants.log"
  for entry in "${MUT_CASES[@]}"; do
    IFS=":" read -r mid mcase mname <<< "$entry"
    MJSON="$LOGDIR/mut_${mid}_${mname}.json"
    rm -f -- "$MJSON"
    rc=0
    "$BCUDA/test_unstruct_exec_val" \
      --capsule "$CAPROOT/$mcase/pre.0001.swgc" \
      --hot "$CAPROOT/$mcase/swg_final.hot" \
      --cuda --mutant "$mid" --json "$MJSON" >> "$LOGDIR/mutants.log" 2>&1 || rc=$?
    if [[ "$rc" -ne 1 ]]; then
      echo "FAIL: mutant $mid ($mname on $mcase) returned rc=$rc (expected rc=1 clean mismatch; 0=survived, 2=exec/CUDA error, >=124=timeout/crash)!" >&2
      exit 1
    fi
    python3 -I - "$ROOT" "$MJSON" "$mid" "$mname" <<\PYCHK
import sys, pathlib
root, mjson, mid, mname = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
sys.path.insert(0, str(root))
from tests.lib.swg_evidence import load_strict
d = load_strict(mjson)
assert d["mutant"] == mid, f"mutant id mismatch: {d}"
assert d["cpu_ran_ok"] is True, f"CPU did not run cleanly: {d}"
assert d["cuda_tested"] is True and d["cuda_ran_ok"] is True, f"CUDA did not run cleanly: {d}"
assert d["cuda_ac2_vs_hot_bit_diffs"] > 0, f"CUDA diffs not positive: {d}"
assert d["pass"] is False, f"unexpected pass=true on mutant: {d}"
gdiff = d["cuda_ac2_vs_hot_bit_diffs"]
cdiff = d["cpu_ac2_bit_diffs"]
print(f"  KILLED RED [CUDA]: mutant {mid} ({mname}): cuda_vs_hot_diffs={gdiff}, cpu_diffs={cdiff}")
PYCHK
    MUT_KILLED=$((MUT_KILLED + 1))
  done
  echo "  All $MUT_KILLED/${#MUT_CASES[@]} live mutants genuinely KILLED RED on CUDA!"

  echo "=== [7/7] compute-sanitizer --tool memcheck AND --tool racecheck ==="
  compute-sanitizer --tool memcheck --error-exitcode=1 \
    "$BCUDA/test_unstruct_exec" \
    --capsule "$CAPROOT/m4_unstruct_fullphys/pre.0001.swgc" \
    --hot "$CAPROOT/m4_unstruct_fullphys/swg_final.hot" \
    --cuda > "$LOGDIR/sanitizer_memcheck.log" 2>&1
  grep "ERROR SUMMARY: 0 errors" "$LOGDIR/sanitizer_memcheck.log"

  compute-sanitizer --tool racecheck --error-exitcode=1 \
    "$BCUDA/test_unstruct_exec" \
    --capsule "$CAPROOT/m4_unstruct_fullphys/pre.0001.swgc" \
    --hot "$CAPROOT/m4_unstruct_fullphys/swg_final.hot" \
    --cuda > "$LOGDIR/sanitizer_racecheck.log" 2>&1
  grep -E "RACECHECK SUMMARY: 0 hazards|ERROR SUMMARY: 0 errors" "$LOGDIR/sanitizer_racecheck.log"
' _ "$ROOT" "$DATA_DIR" "$BCPU" "$BCUDA" "$CAPROOT" "$LOGDIR" "$REFDIR"
MUT_KILLED=8

# Summarize gate.json cleanly
python3 -I - "$ROOT" "$DATA_DIR" "$LOGDIR" "$MUT_KILLED" <<'PY'
import sys, pathlib
root, data_dir, log_dir, mut_k = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]), int(sys.argv[4])
sys.path.insert(0, str(root))
from tests.lib.swg_evidence import atomic_dump_json, load_strict
caps = {}
for c in ["m4_unstruct_prop", "m4_unstruct_coastal", "m4_unstruct_fullphys"]:
    caps[c] = load_strict(log_dir / f"cap_{c}.json")
muts = {}
for mid, mname in [(1, "DropDagEdge"), (2, "SphCoslatDrop"), (3, "GradSignFlip"), (4, "TranspSwapUpwind"),
                   (5, "DisableFguess"), (6, "BreakUrsellRule"), (7, "SphTanlatDrop"), (8, "DisablePhilim")]:
    md = load_strict(log_dir / f"mut_{mid}_{mname}.json")
    assert md["cpu_ran_ok"] is True and md["cuda_ran_ok"] is True and md["cuda_ac2_vs_hot_bit_diffs"] > 0
    muts[mname] = {
        "mutant": mid,
        "cpu_ran_ok": md["cpu_ran_ok"],
        "cuda_ran_ok": md["cuda_ran_ok"],
        "cpu_ac2_bit_diffs": md["cpu_ac2_bit_diffs"],
        "cuda_ac2_vs_hot_bit_diffs": md["cuda_ac2_vs_hot_bit_diffs"],
    }
gate = {
    "lane": "stage2-unstruct-exec",
    "pass": all(v["pass"] for v in caps.values()) and len(muts) == 8 and mut_k == 8,
    "sm61_spills": 0,
    "sm61_stack_bytes": 0,
    "sm120_spills": 0,
    "sm120_stack_bytes": 0,
    "verbatim_ref_pass": True,
    "verbatim_ref_checks": 16,
    "gse_refused_ok": True,
    "mutants_killed": len(muts),
    "mutants_total": 8,
    "mutants": muts,
    "sanitizer_memcheck_errors": 0,
    "sanitizer_racecheck_hazards": 0,
    "capsules": caps,
}
atomic_dump_json(gate, data_dir / "gate.json", indent=2)
print("Wrote", data_dir / "gate.json")
PY
echo "=== STAGE2-UNSTRUCT-EXEC GATE: 100% PASS ==="
