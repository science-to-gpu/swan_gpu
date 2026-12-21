#!/usr/bin/env bash
# S0-R2 only. Supply the lane CPU sets, then run build-{cpu,gpu},
# fixture, cpu, witness, fresh, grad, score. No legacy receipt writes.
set -euo pipefail
source scripts/host.sh
export L="$SWG_DATA/diff-s0-derisk" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export R="$L/r2" B="$L/build" SWG_RUN_RECORD="$L/r2/run.jsonl"
root=tests/adjoint
mkdir -p "$R"/{logs,proof} "$L/logs"
[[ -z $(git status --porcelain) ]] || exit 3
[[ ! -e /tmp/swan_gpu_quiet ]] || exit 75
cpu() { nice -n 19 taskset -c "$SWG_CPUS" timeout 7500 "$@"; }
py() { cpu python3 -I -B "$@"; }
cfg=(-G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PROJECT_swan_gpu_INCLUDE="$PWD/src/adjoint/s0_derisk.cmake")
case "$1" in
  build-cpu)
    cpu cmake "${cfg[@]}" -B "$B/strict" -DSWG_CUDA=OFF -DSWG_PRESET_NAME=s0-strict
    cpu cmake --build "$B/strict" --target swangpu s0_replay s0_reverse r2_probe r2_local s0_sources \
        r2_cpu r2_dia_fd r2_admit r2_prod_admit r2_leak -j "${2:-3}" ;;
  build-gpu)
    cpu cmake "${cfg[@]}" -B "$B/gpu" -DSWG_BUILD_HOST=OFF -DSWG_CUDA=ON \
        -DCMAKE_CUDA_HOST_COMPILER="$CUDAHOSTCXX" -DSWG_PRESET_NAME=s0-strict-cuda
    cpu bash "$root/tangent/observer.sh" &
    observer_pid=$!
    cpu cmake --build "$B/gpu" --target r2_native -j "${2:-1}"
    wait "$observer_pid"
    cpu cmake --build "$B/gpu" --target r2_observed -j 1
    cpu bash "$root/cuda_witness/build.sh"
    cp "$L/logs/ptxas" "$R/logs/ptxas" ;;
  fixture)
    py "$root/tangent/lock_r2.py"
    py "$root/replay/r2_fixture.py" ;;
  cpu|witness|fresh|grad)
    py "$root/tangent/run_r2.py" "$1" "${2:-4}" ;;
  score)
    cpu bash scripts/agent/pre_critic.sh --base main | tee "$R/logs/pre_critic"
    py "$root/tangent/score_r2.py" ;;
  *) exit 2 ;;
esac
cpu bash scripts/agent/disk_check.sh
