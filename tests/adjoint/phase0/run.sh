#!/usr/bin/env bash
# Export the contract CPU sets first. GPU subprocesses acquire their own lock in baseline.execute.
set -euo pipefail
cd "$(dirname "$0")/../../.."
source scripts/host.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
D="$SWG_DATA/diff-phase0-census"
B="$D/build"
here=tests/adjoint/phase0
lane_cpu() { nice -n 19 taskset -c "$SWG_CPUS" "$@"; }
[[ ! -e /tmp/swan_gpu_quiet ]] || exit 75
if [[ ! -e "$B" ]]; then
  # E36. Resolve the host output inside build/<preset>/host before calling Ninja.
  mkdir -p "$B/strict/host"
  ln -s strict/host "$B/host"
fi
lane_cpu cmake -S . -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release -DSWG_CUDA=ON \
  -DSWG_CUDA_ARCH="$SWG_CUDA_ARCH" -DSWG_FP_PROFILE=strict -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
lane_cpu ninja -C "$B" -j6 swangpu batch_fp_tool m1pos_lockstep
lane_cpu c++ -O3 -std=c++17 -DSWG_HAVE_CUDA=1 -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror \
  -Isrc -isystem "$SWG_ENV/conda/targets/x86_64-linux/include" "$here/prefix.cpp" -L"$B" \
  -lswgbatch_fp -lswgbatch -lswgcore -lswgroi -lcudart -ldl -lrt -o "$B/phase0_prefix"
lane_cpu python3 -I -B "$here/selftest.py"
lane_cpu python3 -I -B "$here/run.py"
lane_cpu python3 -I -B "$here/selftest.py" "$D/receipts/phase0_p1_p2.json"
lane_cpu bash scripts/agent/disk_check.sh
