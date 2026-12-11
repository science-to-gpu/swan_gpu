#!/usr/bin/env bash
# Standalone Phase-2 build, verbatim SWAN 41.51 Fortran 0-bit-diff verification,
# 10-deck frozen case.json oracle check, CUDA 0-spill & mutant verification gate
# for lane m3-ext-phys-pack.
#
# DO NOT RUN during CODE-ONLY pause windows (scripts/host.sh enforces $SWG_DATA/PAUSE).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
# shellcheck source=../../scripts/host.sh
source "${ROOT}/scripts/host.sh"

LANE="m3-ext-phys-pack"
GPU_LABEL="${SWG_GPU_LABEL:-${LANE}}"
OUT_DIR="${SWG_DATA}/${LANE}"
BUILD_DIR="${OUT_DIR}/build_gate"
ORACLE_DIR="${OUT_DIR}/oracle_runs"
mkdir -p "${OUT_DIR}" "${BUILD_DIR}" "${ORACLE_DIR}"

cleanup() {
  rm -rf "${BUILD_DIR}" "${ORACLE_DIR}"
}
trap cleanup EXIT

CPUS="${SWG_CPUS:-0,1}"
export LC_ALL=C

# Resolve pinned serial SWAN 41.51 oracle (works in main checkout and any git worktree).
ORACLE_BIN="${SWG_ORACLE_REF:-}"
if [[ -z "${ORACLE_BIN}" ]]; then
  if [[ -x "${ROOT}/oracle/build/serial/swan.exe" ]]; then
    ORACLE_BIN="${ROOT}/oracle/build/serial/swan.exe"
  else
    GIT_COMMON="$(git -C "${ROOT}" rev-parse --git-common-dir 2>/dev/null || true)"
    if [[ -n "${GIT_COMMON}" ]]; then
      MAIN_ROOT="$(cd "${ROOT}" && cd "${GIT_COMMON}/.." && pwd)"
      if [[ -x "${MAIN_ROOT}/oracle/build/serial/swan.exe" ]]; then
        ORACLE_BIN="${MAIN_ROOT}/oracle/build/serial/swan.exe"
      fi
    fi
  fi
fi
if [[ -z "${ORACLE_BIN}" || ! -x "${ORACLE_BIN}" ]]; then
  echo "[FAIL] Pinned serial SWAN 41.51 oracle not found (set SWG_ORACLE_REF)"
  exit 2
fi
ORACLE_OBJ_DIR="$(cd "$(dirname "${ORACLE_BIN}")" && pwd)"

echo "=== [${LANE}] Step 1: Strict CPU build (-Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion -Werror) ==="
nice -n 19 taskset -c "${CPUS}" g++ \
  -std=c++17 -O2 -I"${ROOT}/src" \
  -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion -Werror \
  -ffp-contract=off -fno-fast-math \
  "${ROOT}/tests/m3_ext_phys/test_ext_phys.cpp" \
  -o "${BUILD_DIR}/test_ext_phys_cpu"

echo "=== [${LANE}] Step 2: Strict CUDA build (sm_${SWG_CUDA_ARCH}, --fmad=false, 0-spill enforced) ==="
NVCC_HOST_FLAG=()
if [[ -n "${CUDAHOSTCXX:-}" ]]; then
  NVCC_HOST_FLAG=(-ccbin "${CUDAHOSTCXX}")
fi
nice -n 19 taskset -c "${CPUS}" nvcc \
  "${NVCC_HOST_FLAG[@]}" \
  -x cu -std=c++17 -O2 -I"${ROOT}/src" \
  -arch="sm_${SWG_CUDA_ARCH}" \
  --fmad=false -Werror all-warnings \
  -Xcompiler=-Wall,-Wextra,-Wshadow,-Werror,-ffp-contract=off \
  -Xptxas=-warn-spills,-warn-lmem-usage,-Werror \
  "${ROOT}/tests/m3_ext_phys/test_ext_phys.cpp" \
  -o "${BUILD_DIR}/test_ext_phys_cuda"

echo "=== [${LANE}] Step 3: Offline sm_120 0-spill portability check ==="
nice -n 19 taskset -c "${CPUS}" nvcc \
  "${NVCC_HOST_FLAG[@]}" \
  -x cu -std=c++17 -O2 -I"${ROOT}/src" \
  -arch=sm_120 -cubin \
  --fmad=false -Werror all-warnings \
  -Xcompiler=-Wall,-Wextra,-Wshadow,-Werror,-ffp-contract=off \
  -Xptxas=-warn-spills,-warn-lmem-usage,-Werror \
  "${ROOT}/tests/m3_ext_phys/test_ext_phys.cpp" \
  -o "${BUILD_DIR}/test_ext_phys_sm120.cubin"
echo "[PASS] sm_120 cubin: 0 spills, 0 warnings"

echo "=== [${LANE}] Step 4: Build & run verbatim SWAN 41.51 Fortran reference driver (linked to pinned *.o) ==="
if [[ ! -f "${ORACLE_OBJ_DIR}/swanmain.o" || ! -f "${ORACLE_OBJ_DIR}/swancom3.o" ]]; then
  echo "[FAIL] Compiled pristine SWAN 41.51 object files not found in ${ORACLE_OBJ_DIR}"
  exit 2
fi
objcopy --redefine-sym main=swan_orig_main --redefine-sym MAIN__=swan_orig_MAIN \
  "${ORACLE_OBJ_DIR}/swanmain.o" "${BUILD_DIR}/swanmain_nomain.o"
SWAN_OBJS=()
for obj in "${ORACLE_OBJ_DIR}"/*.o; do
  if [[ "$(basename "${obj}")" == "swanmain.o" ]]; then
    SWAN_OBJS+=("${BUILD_DIR}/swanmain_nomain.o")
  else
    SWAN_OBJS+=("${obj}")
  fi
done
nice -n 19 taskset -c "${CPUS}" gfortran \
  -O -w -fno-second-underscore -fallow-argument-mismatch -ffree-line-length-none \
  -I"${ORACLE_OBJ_DIR}" \
  "${ROOT}/tests/m3_ext_phys/swan4151_ref_driver.f90" \
  "${SWAN_OBJS[@]}" \
  -o "${BUILD_DIR}/swan4151_ref_driver"
timeout 60 nice -n 19 taskset -c "${CPUS}" \
  "${BUILD_DIR}/test_ext_phys_cpu" --dump-inputs "${BUILD_DIR}/inputs.bin"
timeout 60 nice -n 19 taskset -c "${CPUS}" \
  "${BUILD_DIR}/swan4151_ref_driver" "${BUILD_DIR}/inputs.bin" "${BUILD_DIR}/ref_outputs.bin"

echo "=== [${LANE}] Step 5: Verify all 10 m3_ext_* decks against pinned serial oracle & frozen case.json digests ==="
python3 -I "${ROOT}/tests/m3_ext_phys/verify_cases.py" \
  --oracle "${ORACLE_BIN}" \
  --work-dir "${ORACLE_DIR}" \
  --cpus "${CPUS}" \
  --json "${OUT_DIR}/oracle_frozen.json"

echo "=== [${LANE}] Step 6: Execute CPU standalone + 93-check verbatim SWAN 41.51 0-bit-diff + 10M sext_pow_d + 17-mutant suite ==="
timeout 120 nice -n 19 taskset -c "${CPUS}" \
  "${BUILD_DIR}/test_ext_phys_cpu" \
  --fortran-ref "${BUILD_DIR}/ref_outputs.bin" \
  --json "${OUT_DIR}/gate_cpu.json"

echo "=== [${LANE}] Step 7: Execute CUDA standalone + verbatim SWAN 41.51 + 28-check CPU-vs-GPU 0-bit-diff via gpu_run.sh ==="
"${ROOT}/scripts/gpu_run.sh" --label "${GPU_LABEL}" --timeout 120 -- \
  "${BUILD_DIR}/test_ext_phys_cuda" \
  --fortran-ref "${BUILD_DIR}/ref_outputs.bin" \
  --json "${OUT_DIR}/gate_cuda.json"

echo "=== [${LANE}] Step 7b: Live production-path D-M3-HF & D-M3-TGPOW mutant kills on isolated header copies (5/5 RED) ==="
LIVE_MUT_KILLED=0
LIVE_MUT_TOTAL=5
run_live_m3_mutant() {
  local name="$1"
  local header="$2"
  local old_str="$3"
  local new_str="$4"
  local mdir="${BUILD_DIR}/mut_${name}"
  mkdir -p "${mdir}/phys"
  cp "${ROOT}/src/phys/swind_ext.h" "${ROOT}/src/phys/swcap_ext.h" \
     "${ROOT}/src/phys/ssurf_ext.h" "${ROOT}/src/phys/nl_ext.h" "${mdir}/phys/"
  python3 -c '
import pathlib, sys
p = pathlib.Path(sys.argv[1])
txt = p.read_text(encoding="utf-8")
old, new = sys.argv[2], sys.argv[3]
assert old in txt, f"mutant target not found in {p}: {old!r}"
p.write_text(txt.replace(old, new, 1), encoding="utf-8")
' "${mdir}/phys/${header}" "${old_str}" "${new_str}"
  nice -n 19 taskset -c "${CPUS}" g++ \
    -std=c++17 -O2 -I"${mdir}" -I"${ROOT}/src" \
    -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion -Werror \
    -ffp-contract=off -fno-fast-math \
    "${ROOT}/tests/m3_ext_phys/test_ext_phys.cpp" \
    -o "${mdir}/test_mut"
  local rc=0
  timeout 120 nice -n 19 taskset -c "${CPUS}" \
    "${mdir}/test_mut" --fortran-ref "${BUILD_DIR}/ref_outputs.bin" >"${mdir}/out.log" 2>&1 || rc=$?
  if [[ "${rc}" -eq 0 ]]; then
    echo "[FAIL] LIVE MUTANT SURVIVED: ${name} (${header})" >&2
    exit 1
  fi
  LIVE_MUT_KILLED=$((LIVE_MUT_KILLED + 1))
  local diff_line
  diff_line="$(grep -m1 -E "FAIL|DIFF" "${mdir}/out.log" || true)"
  echo "[PASS] live mutant killed (${LIVE_MUT_KILLED}/${LIVE_MUT_TOTAL}): ${name} (${header}, rc=${rc}) ${diff_line}"
}

run_live_m3_mutant "swind4_a2_pow15_revert" "swind_ext.h" \
  "const real ff3 = mul_f(Profile::powf(tautot, real(1.5f)), add_f(fc, fa));" \
  "const real ff3 = mul_f(mul_f(tautot, fd), add_f(fc, fa));"

run_live_m3_mutant "swind4_a3_sigmax6_order" "swind_ext.h" \
  "const real sm3 = mul_f(mul_f(sigmax, sigmax), sigmax);
  const real sigmax6 = mul_f(sm3, sm3);" \
  "const real sm2 = mul_f(sigmax, sigmax);
  const real sigmax6 = mul_f(mul_f(sm2, sm2), sm2);"

run_live_m3_mutant "swind4_sigmax6_1ulp" "swind_ext.h" \
  "const real sigmax6 = mul_f(sm3, sm3);" \
  "const real sigmax6 = math::detail::u32_to_f32(math::detail::f32_to_u32(mul_f(sm3, sm3)) + 1u);"

run_live_m3_mutant "swind4_txhfr_x2" "swind_ext.h" \
  "tauwx = add_f(tauwx, mul_f(txhfr, ufric2));" \
  "tauwx = add_f(tauwx, mul_f(mul_f(txhfr, real(2.0f)), ufric2));"

run_live_m3_mutant "ssurf_tgpow_fma" "ssurf_ext.h" \
  "return fma_d(scale, poly, scale);" \
  "return add_d(scale, mul_d(scale, poly));"

echo "=== [${LANE}] Step 8: Clean scratch & verify disk budget ==="
rm -rf "${BUILD_DIR}" "${ORACLE_DIR}"
"${ROOT}/scripts/agent/disk_check.sh"

echo "=== [${LANE}] GATE PASS ==="
