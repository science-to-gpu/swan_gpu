#!/usr/bin/env bash
set -euo pipefail
: "${SWG_CPUS:?set lane CPUs}"
source scripts/host.sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
B="$SWG_DATA/diff-s1-cpu/build/strict"
cpu_job() { nice -n 19 taskset -c "$SWG_CPUS" timeout 1800 "$@"; }
cpu_job cmake -G Ninja -B "$B" -DSWG_CUDA=OFF -DSWG_PRESET_NAME=s1-strict \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_PROJECT_swan_gpu_INCLUDE="$PWD/src/adjoint/s1_cpu.cmake"
cpu_job cmake --build "$B" --target swangpu s1_cpu -j 4
