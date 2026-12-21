#!/usr/bin/env bash
# Run under the lane CPU mask in the detached snapshot with external linked.
set -euo pipefail
source scripts/host.sh
D="$SWG_DATA/diff-s2-cuda"
C="$D/build/cpuref"
B="$D/build/release"
head=$(git rev-parse HEAD)
[[ -z $(git status --porcelain) && ! -e /tmp/swan_gpu_quiet ]]
if git symbolic-ref -q HEAD; then exit 2; fi
jobs="${2:-2}"
case "$1" in
  cpu)
    export SWG_BACKEND=cpu
    cmake --preset cpu -B "$C" -DCMAKE_PROJECT_swan_gpu_INCLUDE="$PWD/src/adjoint/s1_cpu.cmake"
    timeout 2400 ninja -C "$C" -j "$jobs" swangpu s1_cpu
    ;;
  gpu|red)
    if [[ $1 == gpu ]]; then
      cmake --preset cuda -B "$B" -DCMAKE_PROJECT_swan_gpu_INCLUDE="$PWD/src/adjoint/s2_cuda.cmake"
      timeout 1800 ninja -C "$B" -j "$jobs" swgcore s2_ref s2_schedule
      names=(cuda test narrow)
    else
      names=(NO_W_GUARD NO_OLD NO_XY NO_BOUNDARY BAD_SLOT NO_GROUP)
    fi
    for name in "${names[@]}"; do
      target="s2_$name"
      log="$D/logs/$head.$target.ptxas"
      echo "building $target"
      if ! timeout 1200 ninja -C "$B" -j "$jobs" "$target" > "$log.tmp" 2>&1; then
        tail -n 40 "$log.tmp"
        exit 1
      fi
      if grep -q 'Compiling entry function' "$log.tmp"; then mv "$log.tmp" "$log"; fi
      [[ -s "$log" ]]
    done
    if [[ $1 == gpu ]]; then timeout 900 ninja -C "$B" -j "$jobs" s2_local; fi
    ;;
  *) exit 2 ;;
esac
