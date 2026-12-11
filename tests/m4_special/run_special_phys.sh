#!/usr/bin/env bash
# Verification runner for lane/m4-special-phys-pack.
# Runs:
#   1. Strict CPU C++17 (-Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion -Werror -ffp-contract=off)
#      + ASan/UBSan build & test_special_phys
#   2. Verbatim SWAN 41.51 Fortran oracle driver (swan_verbatim_driver.f90 linked directly against
#      pinned oracle/build/serial/*.o, sha256 bbd80445...) -> 0 bit diffs on all 158 entries
#   3. Strict CUDA sm_61 (--fmad=false -Werror all-warnings, 0 spills) + live GPU run via scripts/gpu_run.sh
#      proving STRICT 0 ULP (0 bit diffs) on EVERY CUDA check AND 0 bit diffs vs verbatim SWAN 41.51
#      + offline sm_120 compile proving 0 warnings & 0 spills
#   4. 10 live mutant kills on isolated scratch copies of all 4 production headers (incl. NG B2 SIN*COS, R19 f5 & f6)
#   5. Pinned serial SWAN 41.51 (bbd80445...) oracle runs on m4_spec_{diffrac,obstacle,veg,ice_mud}
#      (pass --adopt-fixtures to freeze reference SHA-256s in tests/cases/m4_spec_*/case.json)
#
# Usage: bash tests/m4_special/run_special_phys.sh [--adopt-fixtures] [--skip-oracle]
set -euo pipefail
export LC_ALL=C

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
source "$ROOT/scripts/host.sh"

ADOPT_FIXTURES=0
SKIP_ORACLE=0
for arg in "$@"; do
  case "$arg" in
    --adopt-fixtures) ADOPT_FIXTURES=1 ;;
    --skip-oracle) SKIP_ORACLE=1 ;;
    *) echo "[m4_special] unknown arg: $arg" >&2; exit 2 ;;
  esac
done

LANE_DIR="$SWG_DATA/m4-special-phys-pack"
SCRATCH="$LANE_DIR/verify_tmp"
LOG_DIR="$LANE_DIR/logs"
mkdir -p "$SCRATCH" "$LOG_DIR"

cleanup() {
  if [[ "${SCRATCH:-}" == "$SWG_DATA/m4-special-phys-pack/verify_tmp" && -d "$SCRATCH" ]]; then
    rm -rf "$SWG_DATA/m4-special-phys-pack/verify_tmp"
  fi
}
trap cleanup EXIT

CXX="${CXX:-g++}"
FC="${FC:-gfortran}"
NVCC="${NVCC:-nvcc}"
PY="${SWG_PY:-python3}"

# Locate & pin-verify serial SWAN 41.51 oracle (needed for both Step 2 verbatim .o linking and Step 5 fixtures)
ORACLE_EXE="$ROOT/oracle/build/serial/swan.exe"
if [[ ! -x "$ORACLE_EXE" && -x "$SWG_ROOT_MAIN/oracle/build/serial/swan.exe" ]]; then
  mkdir -p "$ROOT/oracle/build/serial"
  ln -sf "$SWG_ROOT_MAIN/oracle/build/serial/swan.exe" "$ORACLE_EXE"
fi
if [[ ! -x "$ORACLE_EXE" ]]; then
  echo "[FAIL] pinned serial oracle not found at $ORACLE_EXE" >&2
  exit 1
fi
EXPECTED_SHA="bbd80445984023a905c26d6f2c684ad087bd3afe2ff33cab4f0aeef397c7302f"
ACTUAL_SHA="$(sha256sum "$ORACLE_EXE" | awk '{print $1}')"
if [[ "$ACTUAL_SHA" != "$EXPECTED_SHA" ]]; then
  echo "[FAIL] oracle sha256 mismatch: got=$ACTUAL_SHA exp=$EXPECTED_SHA" >&2
  exit 1
fi
ORACLE_DIR="$(dirname "$(readlink -f "$ORACLE_EXE")")"

CXX_STRICT_FLAGS=(
  -std=c++17 -O2 "-I$ROOT/src"
  -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion -Werror
  -ffp-contract=off -fno-fast-math
)
CUDA_STRICT_FLAGS=(
  -std=c++17 -O2 "-I$ROOT/src"
  --fmad=false -Werror all-warnings
  "-Xcompiler=-Wall,-Wextra,-Werror,-ffp-contract=off"
  --ptxas-options=-v
)
if [[ -n "${CUDAHOSTCXX:-}" ]]; then
  CUDA_STRICT_FLAGS=(-ccbin "$CUDAHOSTCXX" "${CUDA_STRICT_FLAGS[@]}")
fi

echo "=== [1/5] Strict CPU C++17 + ASan/UBSan build & test ==="
BIN_CPU="$SCRATCH/test_special_phys_cpu"
BIN_ASAN="$SCRATCH/test_special_phys_asan"
nice -n 19 taskset -c "$SWG_CPUS" "$CXX" "${CXX_STRICT_FLAGS[@]}" \
  "$ROOT/tests/m4_special/test_special_phys.cpp" -o "$BIN_CPU" -lm
nice -n 19 taskset -c "$SWG_CPUS" "$CXX" -std=c++17 -O1 -g \
  -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer \
  "-I$ROOT/src" -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion -Werror \
  -ffp-contract=off -fno-fast-math \
  "$ROOT/tests/m4_special/test_special_phys.cpp" -o "$BIN_ASAN" -lm

CPU_VEC="$SCRATCH/cpu_vec.bin"
timeout 60 nice -n 19 taskset -c "$SWG_CPUS" "$BIN_CPU" --dump-vec "$CPU_VEC" | tee "$LOG_DIR/cpu_test.log"
timeout 60 nice -n 19 taskset -c "$SWG_CPUS" "$BIN_ASAN" | tee "$LOG_DIR/asan_test.log"

echo "=== [2/5] Verbatim precompiled SWAN 41.51 (.o) Fortran oracle (0 bit diffs, 158 entries) ==="
BIN_FORT="$SCRATCH/swan_verbatim_driver"
FORT_VEC="$SCRATCH/swan_verbatim_vec.bin"
cp "$ORACLE_DIR/swanmain.o" "$SCRATCH/swanmain_lib.o"
objcopy --redefine-sym main=swan_orig_main --redefine-sym MAIN__=swan_orig_MAIN__ "$SCRATCH/swanmain_lib.o"

SWAN_OBJS=("$SCRATCH/swanmain_lib.o")
for o in "$ORACLE_DIR"/*.o; do
  base="$(basename "$o")"
  if [[ "$base" == "swanmain.o" || "$base" == "swanhcat.o" ]]; then
    continue
  fi
  SWAN_OBJS+=("$o")
done

nice -n 19 taskset -c "$SWG_CPUS" "$FC" -O -fno-second-underscore -fallow-argument-mismatch \
  -Wall -Wextra -Wno-compare-reals -Werror \
  "-I$ORACLE_DIR" "$ROOT/tests/m4_special/swan_verbatim_driver.f90" "${SWAN_OBJS[@]}" \
  -o "$BIN_FORT" -lm
timeout 60 nice -n 19 taskset -c "$SWG_CPUS" "$BIN_FORT" "$FORT_VEC" | tee "$LOG_DIR/swan_verbatim_ref.log"
timeout 60 nice -n 19 taskset -c "$SWG_CPUS" "$BIN_CPU" --compare-vec "$FORT_VEC" | tee "$LOG_DIR/cpu_vs_swan_verbatim.log"

echo "=== [3/5] Strict CUDA sm_${SWG_CUDA_ARCH} + offline sm_120 (0 warnings, 0 spills, 0 ULP) ==="
BIN_CUDA="$SCRATCH/test_special_phys_cuda"
PTX_LOG_DEV="$LOG_DIR/ptxas_sm${SWG_CUDA_ARCH}.log"
PTX_LOG_120="$LOG_DIR/ptxas_sm120.log"

nice -n 19 taskset -c "$SWG_CPUS" "$NVCC" "${CUDA_STRICT_FLAGS[@]}" \
  -gencode "arch=compute_${SWG_CUDA_ARCH},code=sm_${SWG_CUDA_ARCH}" \
  -x cu "$ROOT/tests/m4_special/test_special_phys.cpp" -o "$BIN_CUDA" 2>&1 | tee "$PTX_LOG_DEV"

nice -n 19 taskset -c "$SWG_CPUS" "$NVCC" "${CUDA_STRICT_FLAGS[@]}" \
  -gencode "arch=compute_120,code=sm_120" \
  -c -x cu "$ROOT/tests/m4_special/test_special_phys.cpp" -o "$SCRATCH/test_special_phys_sm120.o" 2>&1 | tee "$PTX_LOG_120"

check_zero_spills() {
  local logfile="$1"
  local label="$2"
  local bad
  bad="$(grep -E "spill (stores|loads)" "$logfile" | grep -v -E "0 bytes spill stores, 0 bytes spill loads" || true)"
  if [[ -n "$bad" ]]; then
    echo "[FAIL] non-zero register spills on $label:" >&2
    echo "$bad" >&2
    exit 1
  fi
  echo "[PASS] 0 register spills verified on $label"
}
check_zero_spills "$PTX_LOG_DEV" "sm_${SWG_CUDA_ARCH}"
check_zero_spills "$PTX_LOG_120" "sm_120"

GPU_LABEL="${SWG_GPU_LABEL:-m4-special-phys-pack}"
"$ROOT/scripts/gpu_run.sh" --label "$GPU_LABEL" --timeout 120 -- \
  "$BIN_CUDA" --compare-vec "$FORT_VEC" | tee "$LOG_DIR/cuda_test.log"

echo "=== [4/5] Live mutant kills on isolated copies of all 4 production headers ==="
MUT_KILLED=0
MUT_TOTAL=10

run_live_mutant() {
  local name="$1"
  local header="$2"
  local find_str="$3"
  local repl_str="$4"
  local mdir="$SCRATCH/mut_${name}"
  mkdir -p "$mdir/phys"
  cp "$ROOT/src/phys/diffraction.h" "$ROOT/src/phys/obstacles.h" \
     "$ROOT/src/phys/vegetation.h" "$ROOT/src/phys/mud_ice.h" "$mdir/phys/"
  "$PY" -c '
import pathlib, sys
p = pathlib.Path(sys.argv[1])
txt = p.read_text(encoding="utf-8")
old, new = sys.argv[2], sys.argv[3]
assert old in txt, f"mutant target not found in {p}: {old!r}"
p.write_text(txt.replace(old, new, 1), encoding="utf-8")
' "$mdir/phys/$header" "$find_str" "$repl_str"
  local mbin="$mdir/test_mut"
  nice -n 19 taskset -c "$SWG_CPUS" "$CXX" -std=c++17 -O2 "-I$mdir" "-I$ROOT/src" \
    -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion -Werror \
    -ffp-contract=off -fno-fast-math \
    "$ROOT/tests/m4_special/test_special_phys.cpp" -o "$mbin" -lm
  local rc=0
  timeout 60 nice -n 19 taskset -c "$SWG_CPUS" "$mbin" --compare-vec "$FORT_VEC" >"$mdir/out.log" 2>&1 || rc=$?
  if [[ "$rc" -eq 0 ]]; then
    echo "[FAIL] LIVE MUTANT SURVIVED: $name ($header)" >&2
    exit 1
  fi
  MUT_KILLED=$((MUT_KILLED + 1))
  echo "[PASS] mutant killed ($MUT_KILLED/$MUT_TOTAL): $name ($header, rc=$rc)"
}

run_live_mutant "diffrac_lape_sign" "diffraction.h" \
  "delta = real(2.0f) * lape / denom;" \
  "delta = real(-2.0f) * lape / denom;"

run_live_mutant "obst_goda_sign" "obstacles.h" \
  "real(1.0f) - math::strict::sinf(pi * (fvh + obet) / (real(2.0f) * ogam))" \
  "real(1.0f) + math::strict::sinf(pi * (fvh + obet) / (real(2.0f) * ogam))"

run_live_mutant "obst_refl_angle" "obstacles.h" \
  "real th_inc = real(2.0f) * beta - th_out;" \
  "real th_inc = real(2.0f) * beta + th_out;"

run_live_mutant "veg_suzuki_term" "vegetation.h" \
  "d_acc = real(3.0f) * sinhk;" \
  "d_acc = real(2.0f) * sinhk;"

run_live_mutant "mud_ng_b2_trig" "mud_ice.h" \
  "* s_dt * c_dt -" \
  "* sh_dt * ch_dt -"

run_live_mutant "mud_ng_br" "mud_ice.h" \
  "const real br = wk * sbltm * (b1 - b2) / (real(2.0f) * b3) + gamma * wk * dm;" \
  "const real br = wk * sbltm * (b1 + b2) / (real(2.0f) * b3) + gamma * wk * dm;"

run_live_mutant "ice_sice_factor" "mud_ice.h" \
  "return real(2.0f) * sice_ki(ip, sig, hiceloc) * cg * aiceloc;" \
  "return real(1.0f) * sice_ki(ip, sig, hiceloc) * cg * aiceloc;"

run_live_mutant "ice_r19_f5_order" "mud_ice.h" \
  "const real f5 = f2 * f3;" \
  "const real f5 = f4 * freq;"

run_live_mutant "ice_r19_f6_order" "mud_ice.h" \
  "const real f6 = f3 * f3;" \
  "const real f6 = f4 * f2;"

run_live_mutant "setup_force_sign" "mud_ice.h" \
  "wf.wfrcx = -(rsxxi * dix + rsxxj * djx + rsxyi * diy + rsxyj * djy);" \
  "wf.wfrcx =  (rsxxi * dix + rsxxj * djx + rsxyi * diy + rsxyj * djy);"

echo "=== [5/5] Pinned serial SWAN 41.51 oracle fixtures ==="
ORACLE_STATUS="SKIPPED"
if [[ "$SKIP_ORACLE" -eq 0 ]]; then
  for cname in m4_spec_diffrac m4_spec_obstacle m4_spec_veg m4_spec_ice_mud; do
    out_dir="$SCRATCH/oracle_${cname}"
    echo "--- running pinned serial SWAN 41.51 on $cname ---"
    "$ROOT/scripts/run_case.sh" "$cname" serial "$out_dir" | tee "$LOG_DIR/oracle_${cname}.log"
    if [[ "$ADOPT_FIXTURES" -eq 1 ]]; then
      "$PY" "$ROOT/oracle/tools/caseman.py" adopt "$cname" "$out_dir"
    else
      "$PY" - "$ROOT" "$cname" "$out_dir" <<'PY'
import pathlib, sys
root = pathlib.Path(sys.argv[1])
sys.path.insert(0, str(root / "tests" / "lib"))
import swg_evidence
cname, out_dir = sys.argv[2], pathlib.Path(sys.argv[3])
cman = swg_evidence.load_strict(str(root / "tests" / "cases" / cname / "case.json"))
run = swg_evidence.load_strict(str(out_dir / "run.json"))
ref_out = cman["reference"]["outputs"]
got_out = run["outputs"]
assert run["status"] == "ok", f"{cname}: run status={run['status']}"
for k, exp in ref_out.items():
    assert k in got_out, f"{cname}: missing output {k}"
    got_sha = got_out[k]["sha256"] if isinstance(got_out[k], dict) else got_out[k]
    exp_sha = exp["sha256"] if isinstance(exp, dict) else exp
    assert got_sha == exp_sha, f"{cname}:{k} sha256 mismatch: got={got_sha} exp={exp_sha}"
print(f"[PASS] {cname}: {len(ref_out)}/{len(ref_out)} frozen output SHA-256 hashes verified byte-for-byte")
PY
    fi
    rm -rf "$SWG_DATA/m4-special-phys-pack/verify_tmp/oracle_${cname}"
  done
  ORACLE_STATUS="PASS"
fi

GATE_JSON="$LANE_DIR/gate.json"
"$PY" - "$ROOT" "$GATE_JSON" "$MUT_KILLED" "$MUT_TOTAL" "$ORACLE_STATUS" "$SWG_CUDA_ARCH" "$ACTUAL_SHA" <<'PY'
import datetime, json, pathlib, sys
root = pathlib.Path(sys.argv[1])
sys.path.insert(0, str(root / "tests" / "lib"))
import swg_evidence
gate = {
    "lane": "m4-special-phys-pack",
    "utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "oracle_sha256": sys.argv[7],
    "cpu_strict_werror": "PASS",
    "cpu_asan_ubsan": "PASS",
    "swan_verbatim_o_0bit_diffs_158_entries": "PASS",
    "cuda_arch": f"sm_{sys.argv[6]}",
    "cuda_0_ulp_bit_identity": "PASS",
    "cuda_0_spills": "PASS",
    "sm120_offline_0_spills": "PASS",
    "live_mutants_killed": f"{sys.argv[3]}/{sys.argv[4]}",
    "serial_oracle_fixtures": sys.argv[5],
    "verdict": "PASS",
}
swg_evidence.atomic_dump_json(gate, sys.argv[2], indent=2)
print(json.dumps(gate, indent=2))
PY

echo "=== ALL M4 SPECIAL PHYSICS CHECKS PASSED ==="
