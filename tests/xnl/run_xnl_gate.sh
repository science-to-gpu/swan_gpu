#!/usr/bin/env bash
# Complete Phase-2 verification gate for lane stage2-xnl-exact (M-S2C):
#   - Strict CPU -Werror & CUDA sm_61 / sm_120 0-spill builds
#   - Verbatim compiled oracle/build/serial/*.o Fortran reference driver (0 bit diffs CPU + CUDA)
#   - Frozen bbd80445 5-deck (IQUAD = 4, 8, 51, 52, 53) SHA-256 verification (20/20 outputs)
#   - compute-sanitizer memcheck + racecheck (0 errors, 0 hazards)
#   - 14/14 built-in mutants + 4/4 live production-path ad-hoc mutants + identity control
#   - Disk cleanup & disk_check.sh verification
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
# shellcheck source=../../scripts/host.sh
source "${ROOT}/scripts/host.sh"

LANE="stage2-xnl-exact"
GPU_LABEL="${SWG_GPU_LABEL:-${LANE}}"
OUT_DIR="${SWG_DATA}/${LANE}"
BUILD_DIR="${OUT_DIR}/build_gate"
ORACLE_DIR="${OUT_DIR}/oracle_runs"
REF_CWD="${BUILD_DIR}/ref_cwd"
mkdir -p "${OUT_DIR}" "${BUILD_DIR}" "${ORACLE_DIR}" "${REF_CWD}"

cleanup() {
  rm -rf "${BUILD_DIR}" "${ORACLE_DIR}"
}
trap cleanup EXIT

CPUS="${SWG_CPUS:-3,9}"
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
  "${ROOT}/tests/xnl/test_xnl.cpp" \
  -o "${BUILD_DIR}/test_xnl_cpu"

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
  "${ROOT}/tests/xnl/test_xnl.cpp" \
  -o "${BUILD_DIR}/test_xnl_cuda"

echo "=== [${LANE}] Step 3: Offline sm_120 0-spill portability check ==="
nice -n 19 taskset -c "${CPUS}" nvcc \
  "${NVCC_HOST_FLAG[@]}" \
  -x cu -std=c++17 -O2 -I"${ROOT}/src" \
  --generate-code arch=compute_120,code=sm_120 -cubin \
  --fmad=false -Werror all-warnings \
  -Xcompiler=-Wall,-Wextra,-Wshadow,-Werror,-ffp-contract=off \
  -Xptxas=-warn-spills,-warn-lmem-usage,-Werror \
  "${ROOT}/tests/xnl/test_xnl.cpp" \
  -o "${BUILD_DIR}/test_xnl_sm120.cubin"
echo "[PASS] sm_120 cubin: 0 spills, 0 warnings"

echo "=== [${LANE}] Step 4: Build & run verbatim SWAN 41.51 Fortran reference driver (linked to pinned *.o) ==="
if [[ ! -f "${ORACLE_OBJ_DIR}/mod_xnl4v5.o" || ! -f "${ORACLE_OBJ_DIR}/swancom4.o" ]]; then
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
  "${ROOT}/tests/xnl/xnl_ref_driver.f90" \
  "${SWAN_OBJS[@]}" \
  -o "${BUILD_DIR}/xnl_ref_driver"

timeout 60 nice -n 19 taskset -c "${CPUS}" \
  "${BUILD_DIR}/test_xnl_cpu" --dump-inputs "${BUILD_DIR}/inputs.bin"
(
  cd "${REF_CWD}"
  timeout 60 nice -n 19 taskset -c "${CPUS}" \
    "${BUILD_DIR}/xnl_ref_driver" "${BUILD_DIR}/inputs.bin" "${BUILD_DIR}/ref_outputs.bin"
)

echo "=== [${LANE}] Step 5: Verify all 5 m5_xnl_* decks against pinned serial oracle & frozen case.json digests (20/20 required) ==="
python3 -I "${ROOT}/tests/xnl/verify_cases.py" \
  --oracle "${ORACLE_BIN}" \
  --work-dir "${ORACLE_DIR}" \
  --cpus "${CPUS}" \
  --json "${OUT_DIR}/oracle_frozen.json"

echo "=== [${LANE}] Step 5b: Negative omission probe (omit swg_final.hot from scratch m5_xnl_wrt53 manifest -> MUST FAIL) ==="
OMIT_DIR="${BUILD_DIR}/omission_neg_cases"
OMIT_JSON="${BUILD_DIR}/omission_neg.json"
rm -rf "${OMIT_DIR}" "${OMIT_JSON}"
mkdir -p "${OMIT_DIR}"
for c in m5_xnl_mdia4 m5_xnl_exp8 m5_xnl_wrt51 m5_xnl_wrt52 m5_xnl_wrt53; do
  cp -r "${ROOT}/tests/cases/${c}" "${OMIT_DIR}/${c}"
done
python3 -I - "${ROOT}" "${OMIT_DIR}/m5_xnl_wrt53/case.json" <<'PY'
import pathlib, sys
sys.path.insert(0, sys.argv[1])
from tests.lib import swg_evidence as ev
p = pathlib.Path(sys.argv[2])
m = ev.load_strict(p)
assert "swg_final.hot" in m["reference"]["outputs"]
del m["reference"]["outputs"]["swg_final.hot"]
ev.atomic_dump_json(m, p, indent=2)
PY
OMIT_RC=0
python3 -I "${ROOT}/tests/xnl/verify_cases.py" \
  --oracle "${ORACLE_BIN}" \
  --work-dir "${BUILD_DIR}/omission_work" \
  --cases-root "${OMIT_DIR}" \
  --cpus "${CPUS}" \
  --json "${OMIT_JSON}" > "${BUILD_DIR}/omission_neg.log" 2>&1 || OMIT_RC=$?
python3 -I - "${ROOT}" "${OMIT_JSON}" "${OMIT_RC}" "${BUILD_DIR}/omission_neg.log" <<'PY'
import pathlib, sys
sys.path.insert(0, sys.argv[1])
from tests.lib import swg_evidence as ev
rc = int(sys.argv[3])
jpath = pathlib.Path(sys.argv[2])
log_txt = pathlib.Path(sys.argv[4]).read_text(encoding="utf-8", errors="replace")
assert rc == 1, f"expected omission negative rc==1, got {rc}:\n{log_txt}"
assert jpath.is_file(), "fresh omission_neg.json was not written"
d = ev.load_strict(jpath)
assert d.get("status") == "FAIL", f"expected status FAIL, got {d.get('status')!r}"
assert d.get("outputs_expected") == 20, f"expected outputs_expected==20, got {d.get('outputs_expected')!r}"
assert "swg_final.hot" in log_txt, f"expected swg_final.hot mentioned in failure log:\n{log_txt}"
print("[PASS] omission negative probe RED (rc=1, status=FAIL, missing swg_final.hot detected)")
PY

echo "=== [${LANE}] Step 6: Execute CPU verbatim SWAN 41.51 0-bit-diff + 14-mutant suite ==="
timeout 120 nice -n 19 taskset -c "${CPUS}" \
  "${BUILD_DIR}/test_xnl_cpu" \
  --fortran-ref "${BUILD_DIR}/ref_outputs.bin" \
  --json "${OUT_DIR}/gate_cpu.json"

echo "=== [${LANE}] Step 7: Execute CUDA sm_${SWG_CUDA_ARCH} verbatim SWAN 41.51 0-bit-diff + 14-mutant suite ==="
"${ROOT}/scripts/gpu_run.sh" --label "${GPU_LABEL}" --timeout 120 -- \
  "${BUILD_DIR}/test_xnl_cuda" \
  --fortran-ref "${BUILD_DIR}/ref_outputs.bin" \
  --json "${OUT_DIR}/gate_cuda.json"

echo "=== [${LANE}] Step 8: compute-sanitizer memcheck & racecheck on CUDA test binary ==="
"${ROOT}/scripts/gpu_run.sh" --label "${GPU_LABEL}" --timeout 180 -- \
  compute-sanitizer --tool memcheck --error-exitcode 1 \
  "${BUILD_DIR}/test_xnl_cuda" --fortran-ref "${BUILD_DIR}/ref_outputs.bin" \
  > "${OUT_DIR}/sanitizer_memcheck.log" 2>&1
grep -E "ERROR SUMMARY|XNL_cuda SUMMARY" "${OUT_DIR}/sanitizer_memcheck.log" | tail -n 5

"${ROOT}/scripts/gpu_run.sh" --label "${GPU_LABEL}" --timeout 180 -- \
  compute-sanitizer --tool racecheck --error-exitcode 1 \
  "${BUILD_DIR}/test_xnl_cuda" --fortran-ref "${BUILD_DIR}/ref_outputs.bin" \
  > "${OUT_DIR}/sanitizer_racecheck.log" 2>&1
grep -E "RACECHECK SUMMARY|ERROR SUMMARY|XNL_cuda SUMMARY" "${OUT_DIR}/sanitizer_racecheck.log" | tail -n 5

echo "=== [${LANE}] Step 9: Live production-path header mutants (5/5 RED) + identity control (PASS) ==="
LIVE_MUT_KILLED=0
LIVE_MUT_TOTAL=5

stage_hdr_copy() {
  local mdir="$1"
  mkdir -p "${mdir}/phys/xnl"
  cp "${ROOT}/src/phys/xnl/xnl_types.h" "${ROOT}/src/phys/xnl/xnl_mdia_exp.h" \
     "${ROOT}/src/phys/xnl/xnl_eval.h" "${ROOT}/src/phys/xnl/xnl_tables.h" \
     "${ROOT}/src/phys/xnl/xnl_cuda.cuh" "${mdir}/phys/xnl/"
}

# Identity control first (unmodified copy MUST complete and PASS with 0 numeric bit diffs)
ID_DIR="${BUILD_DIR}/mut_identity_ctrl"
stage_hdr_copy "${ID_DIR}"
rm -f "${ID_DIR}/id.json"
nice -n 19 taskset -c "${CPUS}" g++ \
  -std=c++17 -O2 -I"${ID_DIR}" -I"${ROOT}/src" \
  -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion -Werror \
  -ffp-contract=off -fno-fast-math \
  "${ROOT}/tests/xnl/test_xnl.cpp" -o "${ID_DIR}/test_id"
timeout 120 nice -n 19 taskset -c "${CPUS}" \
  "${ID_DIR}/test_id" --fortran-ref "${BUILD_DIR}/ref_outputs.bin" --json "${ID_DIR}/id.json" \
  > "${ID_DIR}/out.log" 2>&1
python3 -I - "${ROOT}" "${ID_DIR}/id.json" <<'PY'
import pathlib, sys
sys.path.insert(0, sys.argv[1])
from tests.lib import swg_evidence as ev
d = ev.load_strict(pathlib.Path(sys.argv[2]))
assert d.get("completed") is True, f"identity control incomplete: {d}"
assert d.get("status") == "PASS" and d.get("failed") == 0, f"identity control failed: {d}"
assert d.get("total_numeric_bit_diffs") == 0, f"identity control had bit diffs: {d}"
print(f"[PASS] identity control passed (unmodified production headers, rc=0, passed={d['passed']}, bit_diffs=0)")
PY

run_live_mutant() {
  local name="$1"
  local header="$2"
  local want_check="$3"
  local old_str="$4"
  local new_str="$5"
  local mdir="${BUILD_DIR}/mut_${name}"
  stage_hdr_copy "${mdir}"
  rm -f "${mdir}/mut.json" "${mdir}/out.log"
  python3 -I -c '
import pathlib, sys
p = pathlib.Path(sys.argv[1])
txt = p.read_text(encoding="utf-8")
old, new = sys.argv[2], sys.argv[3]
cnt = txt.count(old)
assert cnt == 1, f"mutant target must appear once in {p} (found {cnt}): {old!r}"
p.write_text(txt.replace(old, new, 1), encoding="utf-8")
' "${mdir}/phys/xnl/${header}" "${old_str}" "${new_str}"
  nice -n 19 taskset -c "${CPUS}" g++ \
    -std=c++17 -O2 -I"${mdir}" -I"${ROOT}/src" \
    -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion -Werror \
    -ffp-contract=off -fno-fast-math \
    "${ROOT}/tests/xnl/test_xnl.cpp" -o "${mdir}/test_mut"
  local rc=0
  timeout 120 nice -n 19 taskset -c "${CPUS}" \
    "${mdir}/test_mut" --fortran-ref "${BUILD_DIR}/ref_outputs.bin" --json "${mdir}/mut.json" \
    > "${mdir}/out.log" 2>&1 || rc=$?
  # Strictly require a genuine completed numeric diff failure (rc==1 + fresh parsed JSON with
  # completed==true, numeric_failed_checks>=1, total_numeric_bit_diffs>0, and want_check failed);
  # compile errors, timeouts (124), missing binaries (127), crashes (>128), or harness errors (2/99) FAIL!
  python3 -I - "${ROOT}" "${mdir}/mut.json" "${rc}" "${name}" "${header}" "${want_check}" "${mdir}/out.log" <<'PY'
import pathlib, sys
sys.path.insert(0, sys.argv[1])
from tests.lib import swg_evidence as ev
jpath = pathlib.Path(sys.argv[2])
rc = int(sys.argv[3])
name, header, want_check = sys.argv[4], sys.argv[5], sys.argv[6]
log_txt = pathlib.Path(sys.argv[7]).read_text(encoding="utf-8", errors="replace")
if rc != 1:
    sys.stderr.write(f"[FAIL] mutant {name} ({header}) did not exit with numeric-diff rc==1 (got rc={rc}):\n{log_txt[-800:]}\n")
    sys.exit(1)
if not jpath.is_file():
    sys.stderr.write(f"[FAIL] mutant {name} ({header}) produced no fresh JSON record (crash/abort?)\n")
    sys.exit(1)
d = ev.load_strict(jpath)
if d.get("completed") is not True or d.get("status") != "FAIL":
    sys.stderr.write(f"[FAIL] mutant {name} ({header}) invalid completion/status: {d}\n")
    sys.exit(1)
nfail = int(d.get("numeric_failed_checks", 0))
ndiffs = int(d.get("total_numeric_bit_diffs", 0))
details = d.get("failed_numeric_details", [])
hit = [x for x in details if isinstance(x, dict) and x.get("name") == want_check and int(x.get("diffs", 0)) > 0]
if nfail < 1 or ndiffs < 1 or not hit:
    sys.stderr.write(f"[FAIL] mutant {name} ({header}) lacked expected numeric diff on {want_check}: nfail={nfail} ndiffs={ndiffs} details={details}\n")
    sys.exit(1)
print(f"  verified numeric kill: check={want_check} diffs={hit[0]['diffs']} max_ulp={hit[0]['max_ulp']} total_bit_diffs={ndiffs} failed_checks={nfail}")
PY
  LIVE_MUT_KILLED=$((LIVE_MUT_KILLED + 1))
  echo "[PASS] live production mutant killed (${LIVE_MUT_KILLED}/${LIVE_MUT_TOTAL}): ${name} (${header}, rc=${rc}, target=${want_check})"
}

run_live_mutant "mdia4_cons_bias" "xnl_mdia_exp.h" "cpu_iquad4_mdia_memnl4_vs_o" \
  "  // swancom4.ftn:2221-2227 CONS (strict expf matching glibc 2.44)
  const real x = mdia_detail::max_r(mul_f(mul_f(real(0.75f), dep), kmespc), real(0.5f));" \
  "  // swancom4.ftn:2221-2227 CONS (strict expf matching glibc 2.44)
  const real x = mdia_detail::max_r(mul_f(mul_f(real(0.70f), dep), kmespc), real(0.5f));"

run_live_mutant "xnl_t13_nprod_sign" "xnl_eval.h" "cpu_iquad51_serial_xnl_vs_o" \
  "t13 = add_f(t13, mul_f(rterm, nprod));" \
  "t13 = sub_f(t13, mul_f(rterm, nprod));"

run_live_mutant "xc_webb_p8_bias" "xnl_tables.h" "cpu_xc_webb_vs_o" \
  "real c25 = real(2.5f);" \
  "real c25 = real(2.4f);"

run_live_mutant "xc_hh_pi4_bias" "xnl_tables.h" "cpu_xc_hh_vs_o" \
  "constexpr real pi4 = real(0.785398163f);" \
  "constexpr real pi4 = real(0.780000000f);"

run_live_mutant "q_addtail_diag_exp" "xnl_eval.h" "cpu_iquad51_serial_diag_vs_o" \
  "const real d_tail = sub_f(add_f(real(12.0f), mul_f(real(2.0f), pf_tail)), real(1.0f));" \
  "const real d_tail = sub_f(add_f(real(11.0f), mul_f(real(2.0f), pf_tail)), real(1.0f));"

echo "=== [${LANE}] Step 10: Clean scratch & verify disk budget ==="
rm -rf "${BUILD_DIR}" "${ORACLE_DIR}"
"${ROOT}/scripts/agent/disk_check.sh"

echo "=== [${LANE}] GATE PASS ==="
