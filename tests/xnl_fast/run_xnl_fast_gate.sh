#!/usr/bin/env bash
# ADR-0008 Mode-2 FastExact (Lane C: xnl-fast-mode) End-to-End Verification & Gate Script.
#
# Verifies:
#   1. Strict CPU compilation (-Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion -Werror)
#   2. Zero-spill, 0 B lmem, <=64 reg CUDA compilation on BOTH host $SWG_CUDA_ARCH (sm_61) AND offline sm_120
#   3. Authoritative CPU de-risk sweep (10 spectra, 4 depths, 10 perturbed bathys, F1-F5) -> derisk_summary.json
#   4. Full GPU+CPU fidelity, conservation, 0-rebuild bathy updates, mutant kXnlCrownMutSilentFast kill,
#      and interleaved A/B G3 speed benchmark on locked idle GPU -> gate_xnl_fast.json
#   5. compute-sanitizer memcheck / racecheck / synccheck (0/0/0) on locked GPU
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

export SWG_CPUS="${SWG_CPUS:-4,10}"
# shellcheck source=/dev/null
source scripts/host.sh

OUT_DIR="${1:-${SWG_DATA}/xnl-fast-mode}"
BUILD_DIR="${OUT_DIR}/build_gate"
mkdir -p "${OUT_DIR}" "${BUILD_DIR}"

cleanup() {
  rm -rf "${BUILD_DIR}"
}
trap cleanup EXIT

echo "=== [1/6] Strict CPU Header Compile Check ==="
cat > "${BUILD_DIR}/cpu_hdr_check.cpp" << 'EOF'
#include "phys/xnl/xnl_fast_cuda.cuh"
int main() { return 0; }
EOF
nice -n 19 taskset -c "${SWG_CPUS}" timeout 60 g++ -std=c++17 -O3 -Isrc \
  -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion -Werror \
  "${BUILD_DIR}/cpu_hdr_check.cpp" -o "${BUILD_DIR}/cpu_hdr_check"
echo "PASS: strict CPU headers"

HOST_SM="sm_${SWG_CUDA_ARCH#sm_}"
echo "=== [2/6] CUDA Zero-Spill Register Check (${HOST_SM} + offline sm_120) ==="
cat > "${BUILD_DIR}/cu_reg_check.cu" << 'EOF'
#include "phys/xnl/xnl_fast_cuda.cuh"
void inst_all(const swg::phys::xnl::XnlFastDeepDevicePlan& dv, const swg::phys::xnl::XnlFastFroudeDevicePlan& fv,
              swg::phys::xnl::XnlFastKnobs k, swg::phys::xnl::XnlHoistLaunchArgs a) {
  (void)swg::phys::xnl::xnl_fast_launch_deep_gpu<false>(dv, k, swg::phys::xnl::XnlMode::kFast, true, a, nullptr);
  (void)swg::phys::xnl::xnl_fast_launch_froude_gpu<false>(fv, k, swg::phys::xnl::XnlMode::kFast, true, a, nullptr);
  (void)swg::phys::xnl::xnl_fast_launch_deep_gpu<true>(dv, k, swg::phys::xnl::XnlMode::kFast, true, a, nullptr);
  (void)swg::phys::xnl::xnl_fast_launch_froude_gpu<true>(fv, k, swg::phys::xnl::XnlMode::kFast, true, a, nullptr);
}
EOF
nice -n 19 taskset -c "${SWG_CPUS}" timeout 120 nvcc -std=c++17 -O3 -arch="${HOST_SM}" -Isrc \
  -c "${BUILD_DIR}/cu_reg_check.cu" -o "${BUILD_DIR}/reg_host.o" \
  -Xptxas=-v,-warn-spills,-warn-lmem-usage,-Werror -Werror all-warnings -Wno-deprecated-gpu-targets \
  2>&1 | tee "${OUT_DIR}/ptxas_${HOST_SM}.log"
nice -n 19 taskset -c "${SWG_CPUS}" timeout 120 nvcc -std=c++17 -O3 -arch=sm_120 -Isrc \
  -c "${BUILD_DIR}/cu_reg_check.cu" -o "${BUILD_DIR}/reg_sm120.o" \
  -Xptxas=-v,-warn-spills,-warn-lmem-usage,-Werror -Werror all-warnings \
  2>&1 | tee "${OUT_DIR}/ptxas_sm_120.log"
echo "PASS: 0 spills / 0 B lmem on ${HOST_SM} and sm_120"

echo "=== [3/6] Authoritative CPU De-Risk Sweep (Arms F1-F5) ==="
nice -n 19 taskset -c "${SWG_CPUS}" timeout 90 g++ -std=c++17 -O3 -Isrc -Itests/xnl_fast \
  -Wall -Wextra -Wpedantic -Wshadow -Werror \
  tests/xnl_fast/derisk_fast_cpu.cpp -o "${BUILD_DIR}/derisk_fast_cpu"
nice -n 19 taskset -c "${SWG_CPUS}" timeout 300 "${BUILD_DIR}/derisk_fast_cpu" "${OUT_DIR}/derisk_summary.json" \
  2>&1 | tee "${OUT_DIR}/derisk_cpu.log"

echo "=== [4/6] Build CUDA Test & Benchmark Suite ==="
nice -n 19 taskset -c "${SWG_CPUS}" timeout 120 nvcc -std=c++17 -O3 -arch="${HOST_SM}" \
  -Isrc -Itests/xnl_fast tests/xnl_fast/test_xnl_fast.cu -o "${BUILD_DIR}/test_xnl_fast" \
  -Xptxas=-v,-warn-spills,-warn-lmem-usage,-Werror -Wno-deprecated-gpu-targets

echo "=== [5/6] Full GPU Fidelity, Conservation, 0-Rebuild Bathy, Mutant & G3 Speed Benchmark ==="
setsid -w scripts/gpu_run.sh --label xnl-fast-mode -- timeout 300 \
  "${BUILD_DIR}/test_xnl_fast" --npts 512 --repeats 7 --json "${OUT_DIR}/gate_xnl_fast.json" < /dev/null \
  2>&1 | tee "${OUT_DIR}/gpu_gate.log"

echo "=== [6/6] compute-sanitizer (memcheck / racecheck / synccheck) ==="
for tool in memcheck racecheck synccheck; do
  echo "--- compute-sanitizer --tool ${tool} ---"
  setsid -w scripts/gpu_run.sh --label xnl-fast-mode -- timeout 240 \
    compute-sanitizer --tool "${tool}" --error-exitcode 99 \
    "${BUILD_DIR}/test_xnl_fast" --sanitizer < /dev/null \
    2>&1 | tee "${OUT_DIR}/sanitizer_${tool}.log"
done

echo "=== ALL ADR-0008 MODE-2 FAST-EXACT GATES PASSED ==="
