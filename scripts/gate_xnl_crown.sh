#!/usr/bin/env bash
# Unified ADR-0008 Crown-Jewel XNL/WRT Gate (Integrated across Lanes A+B+C+D)
#
# Explicit Modes (fail-closed; NEVER falls back to legacy tests/xnl/test_xnl.cpp):
#   --oracle-only : Steps 1-6 (lint, scorer --selftest, pristine serial baseline, FP64 conservation,
#                   14-deck oracle SHA-256 + branch verify, ABBA --selftest, disk_check.sh).
#                   Prints "ORACLE-ONLY GATE PASS" (NEVER "CROWN-JEWEL GATE PASS").
#   --strict-only : (DEFAULT, alias --with-gpu) Runs Steps 1-6 PLUS audit_release (4/4 DSOs),
#                   offline sm_120 0-spill compiles of all XNL CUDA TUs, integrated Mode-1 GPU proofs
#                   (standalone 2-Ring + 14 crown decks hosted/S2 + M1-POS IQUAD=51/52/53 + 21 G1
#                   mutants + refusals + Haringvliet01 72/72 control + >=10-trial paired ABBA for
#                   standalone 2-Ring and 2D 100x100 IQUAD=51 E2E + compute-sanitizer 0/0/0),
#                   assembles fresh crown_strict_evidence.json and scores via
#                   score_xnl_crown.py --mode strict -> "CROWN-JEWEL STRICT GATE PASS".
#   --full        : (alias --with-fast) Runs --strict-only PLUS Mode-2 (test_xnl_fast) head-to-head
#                   and scores BOTH strict G1+G3 and fast G2+G3 via score_xnl_crown.py --mode full.
#                   FAILS CLOSED if Mode 2 does not satisfy ALL G2 + G3 criteria against real Mode 1.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
# shellcheck source=host.sh
source "${ROOT}/scripts/host.sh"

LANE="${SWG_LANE:-xnl-crown-integrate}"
GPU_LABEL="${SWG_GPU_LABEL:-${LANE}}"
CPUS="${SWG_CPUS:-0,1,2,3,6,7,8,9}"
SERIAL_CPU="${SWG_SERIAL_CPU:-${CPUS%%,*}}"
BUILD_DIR="${SWG_XNL_BUILD_DIR:-${ROOT}/build/cuda}"
OUT_DIR="${SWG_DATA}/${LANE}"
TMP_DIR="${OUT_DIR}/gate_tmp"
GATE_MODE="strict-only"
PINNED_BASE_COMMIT="abfbc915831613bacbcc265bba2c640f10e0164f"
if [[ -n "${SWG_BASE_COMMIT:-}" && "${SWG_BASE_COMMIT}" != "${PINNED_BASE_COMMIT}" ]]; then
  echo "[FAIL] SWG_BASE_COMMIT override (${SWG_BASE_COMMIT}) is disallowed (Astra A9): pinned base is ${PINNED_BASE_COMMIT}" >&2
  exit 2
fi
BASE_COMMIT="${PINNED_BASE_COMMIT}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --oracle-only)
      GATE_MODE="oracle-only"
      shift
      ;;
    --strict-only|--with-gpu)
      GATE_MODE="strict-only"
      shift
      ;;
    --full|--with-fast)
      GATE_MODE="full"
      shift
      ;;
    --build-dir)
      [[ $# -ge 2 ]] || { echo "[FAIL] --build-dir requires a path" >&2; exit 2; }
      BUILD_DIR="$2"
      shift 2
      ;;
    --evidence-json)
      echo "[FAIL] --evidence-json override is disallowed (Opus A1 / Astra A8): gate scores only freshly assembled evidence" >&2
      exit 2
      ;;
    --m1pos-baseline-bench)
      echo "[FAIL] --m1pos-baseline-bench override is disallowed (Astra A9): gate always builds external baseline from pinned detached SWG_BASE_COMMIT (${BASE_COMMIT})" >&2
      exit 2
      ;;
    *)
      echo "[FAIL] unknown option: $1" >&2
      exit 2
      ;;
  esac
done

mkdir -p "${OUT_DIR}" "${TMP_DIR}"

# R7 (Opus B3 / Astra A8): Unlink stale evidence & score JSONs at startup so stale files can NEVER be scored!
rm -f -- "${OUT_DIR}/crown_strict_evidence.json" "${OUT_DIR}/crown_strict_score.json" \
         "${OUT_DIR}/crown_full_evidence.json" "${OUT_DIR}/crown_full_score.json"

BASE_WT_DIR="${TMP_DIR}/base_m1pos_wt"
cleanup() {
  if [[ -d "${BASE_WT_DIR}" ]]; then
    git -C "${ROOT}" worktree remove --force "${BASE_WT_DIR}" >/dev/null 2>&1 || true
  fi
  rm -rf -- "${TMP_DIR}"
}
trap cleanup EXIT

# R7 (Opus B3 / Astra A8): --full fails closed explicitly BEFORE scoring because Mode 2 is DEFERRED!
if [[ "${GATE_MODE}" == "full" ]]; then
  echo "[FAIL] gate_xnl_crown.sh --full: Mode 2 is DEFERRED (IQUAD=53 F4 q_symmetry cliff & IQUAD=51/52 < 3.0x single-eval) — --full cannot pass without Mode-2 G2+G3 evidence" >&2
  exit 1
fi

find_bin() {
  local name="$1"
  local d
  for d in "${BUILD_DIR}" "${BUILD_DIR}/bin" "${BUILD_DIR}/tests/xnl" "${BUILD_DIR}/tests/xnl_hoist" "${BUILD_DIR}/tests/xnl_fast" "${BUILD_DIR}/host" "${BUILD_DIR}/val/host"; do
    if [[ -x "${d}/${name}" ]]; then
      echo "${d}/${name}"
      return 0
    fi
  done
  return 1
}

# Fail closed upfront in --strict-only / --full if integrated ADR-0008 artifacts are missing.
BIN_FAST=""
if [[ "${GATE_MODE}" != "oracle-only" ]]; then
  MISSING=()
  [[ -f "${ROOT}/src/phys/xnl/xnl_2ring_cuda.cuh" ]] || MISSING+=("src/phys/xnl/xnl_2ring_cuda.cuh")
  for req in test_xnl_cpu test_xnl_2ring test_xnl_2ring_cuda bench_xnl_2ring \
             test_xnl_hoist test_xnl_hoist_val test_xnl_hoist_prod bench_xnl_e2e \
             m1pos_lockstep m1pos_bench; do
    if ! find_bin "${req}" >/dev/null; then
      MISSING+=("${req} (under ${BUILD_DIR})")
    fi
  done
  [[ -x "${BUILD_DIR}/host/swangpu" ]] || MISSING+=("host/swangpu (under ${BUILD_DIR})")
  [[ -x "${BUILD_DIR}/val/host/swangpu" ]] || MISSING+=("val/host/swangpu (under ${BUILD_DIR})")
  [[ -x "${BUILD_DIR}/val_prod/host/swangpu" ]] || MISSING+=("val_prod/host/swangpu (under ${BUILD_DIR})")
  if [[ "${GATE_MODE}" == "full" ]]; then
    if ! BIN_FAST="$(find_bin test_xnl_fast)"; then
      MISSING+=("test_xnl_fast (under ${BUILD_DIR})")
    fi
  fi
  if [[ ${#MISSING[@]} -ne 0 ]]; then
    echo "[FAIL] gate_xnl_crown.sh --${GATE_MODE}: missing required integrated ADR-0008 artifacts (fail-closed):" >&2
    for m in "${MISSING[@]}"; do
      echo "  - ${m}" >&2
    done
    exit 1
  fi
fi

# Resolve pinned serial SWAN 41.51 oracle (bbd80445)
ORACLE_BIN="${SWG_ORACLE_REF:-}"
if [[ -z "${ORACLE_BIN}" ]]; then
  if [[ -x "${ROOT}/oracle/build/serial/swan.exe" ]]; then
    ORACLE_BIN="${ROOT}/oracle/build/serial/swan.exe"
  elif [[ -x "${SWG_ROOT_MAIN}/oracle/build/serial/swan.exe" ]]; then
    ORACLE_BIN="${SWG_ROOT_MAIN}/oracle/build/serial/swan.exe"
  fi
fi
if [[ -z "${ORACLE_BIN}" || ! -x "${ORACLE_BIN}" ]]; then
  echo "[FAIL] Pinned serial SWAN 41.51 oracle not found (set SWG_ORACLE_REF)" >&2
  exit 2
fi

echo "=== [${LANE}] Step 1: Zero-.pyc hygiene & swg_evidence lint ==="
PYC_COUNT="$(find "${ROOT}/tests/xnl_v2" "${ROOT}/tools/xnl_bench" -name '*.pyc' -o -name '__pycache__' 2>/dev/null | wc -l)"
if [[ "${PYC_COUNT}" -ne 0 ]]; then
  echo "[FAIL] Found ${PYC_COUNT} .pyc/__pycache__ entries under owned dirs" >&2
  exit 1
fi
python3 -I -B "${ROOT}/tests/lib/swg_evidence.py" lint \
  "${ROOT}/tests/xnl_v2/bench_serial_wrt.py" \
  "${ROOT}/tests/xnl_v2/mk_crown_fixtures.py" \
  "${ROOT}/tests/xnl_v2/verify_crown_oracle.py" \
  "${ROOT}/tests/xnl_v2/score_xnl_crown.py" \
  "${ROOT}/tests/xnl_v2/assemble_crown_evidence.py" \
  "${ROOT}/tools/xnl_bench/run_xnl_bench.py" \
  "${ROOT}/scripts/gate_xnl_crown.sh"

echo "=== [${LANE}] Step 2: Independent FP64 conservation & fidelity scorer --selftest ==="
python3 -I -B "${ROOT}/tests/xnl_v2/score_xnl_crown.py" --selftest

echo "=== [${LANE}] Step 3: True pristine gfortran serial WRT baseline (MSC=31, MDC=36, >=10 trials) ==="
python3 -I -B "${ROOT}/tests/xnl_v2/bench_serial_wrt.py" \
  --oracle "${ORACLE_BIN}" \
  --cpu "${SERIAL_CPU}" \
  --trials 12 \
  --pts-per-trial 3 \
  --verify-ref-driver \
  --dump-cons "${TMP_DIR}/serial_cons_dump.bin" \
  --out-json "${OUT_DIR}/serial_wrt_baseline.json"

echo "=== [${LANE}] Step 4: FP64 native & SWAN Q_CHKCONS conservation cross-check ==="
python3 -I -B "${ROOT}/tests/xnl_v2/score_xnl_crown.py" \
  --check-cons-bin "${TMP_DIR}/serial_cons_dump.bin" \
  --out-json "${OUT_DIR}/serial_conservation.json"

echo "=== [${LANE}] Step 5: Verify 14 ADR-0008 Crown-Jewel oracle decks (56/56 SHA-256 + branch proofs) ==="
python3 -I -B "${ROOT}/tests/xnl_v2/verify_crown_oracle.py" \
  --oracle "${ORACLE_BIN}" \
  --work-dir "${TMP_DIR}/oracle_runs" \
  --manifest "${ROOT}/tests/xnl_v2/oracle_manifests.json" \
  --cpus "${CPUS}" \
  --out-json "${OUT_DIR}/crown_oracle_verify.json"

echo "=== [${LANE}] Step 6: Paired ABBA benchmark harness --selftest ==="
python3 -I -B "${ROOT}/tools/xnl_bench/run_xnl_bench.py" \
  --selftest \
  --serial-baseline-json "${OUT_DIR}/serial_wrt_baseline.json"

if [[ "${GATE_MODE}" == "oracle-only" ]]; then
  echo "=== [${LANE}] Step 7: Clean temp, verify 0 .pyc & disk_check.sh ==="
  rm -rf -- "${TMP_DIR}"
  PYC_AFTER="$(find "${ROOT}/tests/xnl_v2" "${ROOT}/tools/xnl_bench" -name '*.pyc' -o -name '__pycache__' 2>/dev/null | wc -l)"
  if [[ "${PYC_AFTER}" -ne 0 ]]; then
    echo "[FAIL] Found ${PYC_AFTER} .pyc/__pycache__ entries after oracle-only run" >&2
    exit 1
  fi
  "${ROOT}/scripts/agent/disk_check.sh"
  echo "=== [${LANE}] ORACLE-ONLY GATE PASS ==="
  exit 0
fi

echo "=== [${LANE}] Step 7a: Release/Val DSO audit (audit_release.py 4/4 DSOs) ==="
python3 -I -B "${ROOT}/tests/m1pos/audit_release.py" \
  --build-cuda "${BUILD_DIR}" \
  --json "${OUT_DIR}/audit_release.json"

echo "=== [${LANE}] Step 7b: Offline sm_120 0-spill portability check of all 6 XNL/S2/M1-POS/Fast CUDA TUs ==="
NVCC_HOST_FLAG=()
if [[ -n "${CUDAHOSTCXX:-}" ]]; then
  NVCC_HOST_FLAG=(-ccbin "${CUDAHOSTCXX}")
fi
: > "${OUT_DIR}/sm120_ptxas.log"
for tu in \
  "${ROOT}/src/phys/xnl/xnl_2ring_adapter_cuda.cu" \
  "${ROOT}/src/phys/xnl/xnl_2ring_adapter_val_cuda.cu" \
  "${ROOT}/tests/xnl/test_xnl_2ring_cuda.cu" \
  "${ROOT}/src/s2/s2_exec_cuda.cu" \
  "${ROOT}/src/point/m1pos_exec_cuda.cu" \
  "${ROOT}/tests/xnl_fast/test_xnl_fast.cu"; do
  echo "=== sm_120: ${tu} ===" >> "${OUT_DIR}/sm120_ptxas.log"
  nice -n 19 taskset -c "${CPUS}" nvcc \
    "${NVCC_HOST_FLAG[@]}" \
    -x cu -std=c++17 -O2 -I"${ROOT}/src" \
    --generate-code arch=compute_120,code=sm_120 -cubin \
    --fmad=false -Werror all-warnings \
    -Xcompiler=-Wall,-Wextra,-Wshadow,-Werror,-ffp-contract=off \
    -Xptxas=-v,-warn-spills,-warn-lmem-usage,-Werror \
    "${tu}" \
    -o "${TMP_DIR}/$(basename "${tu}").sm120.cubin" >> "${OUT_DIR}/sm120_ptxas.log" 2>&1
  rm -f -- "${TMP_DIR}/$(basename "${tu}").sm120.cubin"
done
echo "[PASS] Offline sm_120 0-spill check: all 6 XNL/S2/M1-POS/Fast CUDA TUs compiled with 0 spills, 0 lmem, 0 warnings"

# R8 / Astra A9: ALWAYS build external baseline m1pos_bench inside TMP_DIR/base_m1pos from pinned detached BASE_COMMIT!
BASE_COMMIT_SHA="$(git -C "${ROOT}" rev-parse --verify "${BASE_COMMIT}^{commit}")"
echo "=== [${LANE}] Step 7b2: Building external main (${BASE_COMMIT_SHA}) m1pos_bench baseline in temp worktree ==="
rm -rf -- "${BASE_WT_DIR}" "${TMP_DIR}/base_m1pos"
git -C "${ROOT}" worktree add --detach "${BASE_WT_DIR}" "${BASE_COMMIT_SHA}" >/dev/null
nice -n 19 taskset -c "${CPUS}" cmake -S "${BASE_WT_DIR}" -B "${TMP_DIR}/base_m1pos" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++ -DSWG_CUDA=ON \
  -DCMAKE_CUDA_COMPILER="${CUDA_HOME}/bin/nvcc" \
  -DCMAKE_CUDA_HOST_COMPILER="${CUDAHOSTCXX}" \
  -DCMAKE_CUDA_ARCHITECTURES="${SWG_CUDA_ARCH:-61}" \
  >/dev/null
nice -n 19 taskset -c "${CPUS}" ninja -C "${TMP_DIR}/base_m1pos" -j8 m1pos_bench >/dev/null
M1POS_BASE_BENCH="${TMP_DIR}/base_m1pos/m1pos_bench"
if [[ ! -x "${M1POS_BASE_BENCH}" ]]; then
  echo "[FAIL] Failed to build external baseline m1pos_bench from ${BASE_COMMIT_SHA}" >&2
  exit 1
fi

SCORE_MODE="strict"
EV_PATH="${OUT_DIR}/crown_strict_evidence.json"
SCORE_OUT="${OUT_DIR}/crown_strict_score.json"

echo "=== [${LANE}] Step 7c: End-to-end integrated Mode-1 GPU proofs, ABBA & sanitizers ==="
python3 -I -B "${ROOT}/tests/xnl_v2/assemble_crown_evidence.py" \
  --build-dir "${BUILD_DIR}" \
  --oracle "${ORACLE_BIN}" \
  --out-dir "${OUT_DIR}" \
  --tmp-dir "${TMP_DIR}/assemble" \
  --cpus "${CPUS}" \
  --gpu-label "${GPU_LABEL}" \
  --serial-baseline-json "${OUT_DIR}/serial_wrt_baseline.json" \
  --sm120-log "${OUT_DIR}/sm120_ptxas.log" \
  --audit-json "${OUT_DIR}/audit_release.json" \
  --m1pos-baseline-bench "${M1POS_BASE_BENCH}" \
  --m1pos-baseline-commit "${BASE_COMMIT_SHA}" \
  --out-json "${EV_PATH}"

if [[ ! -f "${EV_PATH}" ]]; then
  echo "[FAIL] Missing freshly assembled evidence JSON: ${EV_PATH}" >&2
  exit 1
fi

GIT_HEAD_SHA="$(git -C "${ROOT}" rev-parse HEAD)"
echo "=== [${LANE}] Step 7e: Independent ADR-0008 scorer (--mode ${SCORE_MODE}, --expect-git-head ${GIT_HEAD_SHA}, --enforce-stretch) ==="
python3 -I -B "${ROOT}/tests/xnl_v2/score_xnl_crown.py" \
  --mode "${SCORE_MODE}" \
  --expect-git-head "${GIT_HEAD_SHA}" \
  --enforce-stretch \
  --score-json "${EV_PATH}" \
  --out-json "${SCORE_OUT}"

echo "=== [${LANE}] Step 8: Clean temp, verify 0 .pyc & disk_check.sh ==="
if [[ -d "${BASE_WT_DIR}" ]]; then
  git -C "${ROOT}" worktree remove --force "${BASE_WT_DIR}" >/dev/null 2>&1 || true
fi
rm -rf -- "${TMP_DIR}"
PYC_AFTER="$(find "${ROOT}/tests/xnl_v2" "${ROOT}/tools/xnl_bench" -name '*.pyc' -o -name '__pycache__' 2>/dev/null | wc -l)"
if [[ "${PYC_AFTER}" -ne 0 ]]; then
  echo "[FAIL] Found ${PYC_AFTER} .pyc/__pycache__ entries after gate run" >&2
  exit 1
fi
"${ROOT}/scripts/agent/disk_check.sh"

if [[ "${GATE_MODE}" == "full" ]]; then
  echo "=== [${LANE}] CROWN-JEWEL FULL GATE PASS ==="
else
  echo "=== [${LANE}] CROWN-JEWEL STRICT GATE PASS ==="
fi
