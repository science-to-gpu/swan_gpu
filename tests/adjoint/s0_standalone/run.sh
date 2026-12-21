#!/usr/bin/env bash
# Invoke from repository root on the S0 lane. Standalone evidence only.
set -euo pipefail
export SWG_CPUS="3,4,5,9,10,11" SWG_CPUS_TIMING="3,4"
source scripts/host.sh
export L="$SWG_DATA/diff-s0-derisk" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export B="$L/build" SWG_RUN_RECORD="$L/run.jsonl"
root=tests/adjoint
mkdir -p "$B" "$L/logs" "$L/receipts"
cpu() { nice -n 19 taskset -c "$SWG_CPUS" "$@"; }
py() { cpu timeout 7200 python3 -I -B "$@"; }
record() {
  local path="$L/receipts/$1.json"
  shift
  cpu timeout 1200 "$@" >"$path.tmp"
  mv "$path.tmp" "$path"
}
cfg=(-G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PROJECT_swan_gpu_INCLUDE="$PWD/src/adjoint/s0_derisk.cmake")
decks=(m1b_surf m1b_roi_surfspot_a haringvliet01)
case "${1:-}" in
  build)
    cpu cmake "${cfg[@]}" -B "$B/strict" -DSWG_CUDA=OFF -DSWG_PRESET_NAME=s0-strict
    cpu timeout 1800 cmake --build "$B/strict" --target s0_probe s0_replay swangpu -j 4
    cpu cmake "${cfg[@]}" -B "$B/score" -DSWG_BUILD_HOST=OFF -DSWG_CUDA=OFF -DSWG_PRESET_NAME=s0-strict
    cpu timeout 1800 cmake --build "$B/score" --target s0_probe s0_forward_fd s0_reverse s0_local \
      s0_sources s0_diagnose s0_depth s0_audit -j 4
    cpu cmake "${cfg[@]}" -B "$B/gpu" -DSWG_BUILD_HOST=OFF -DSWG_CUDA=ON \
      -DCMAKE_CUDA_HOST_COMPILER="$CUDAHOSTCXX" -DSWG_PRESET_NAME=s0-strict-cuda
    cpu timeout 3600 cmake --build "$B/gpu" --target s0_forward_fd -j 1
    cpu timeout 300 bash "$root/cuda_witness/build.sh"
    ;;
  replay)
    py "$root/replay/fixtures.py"
    for d in "${decks[@]}"; do record "$d.r1" "$B/strict/s0_replay" "$L/$d.0001.swgc"; done
    ;;
  tangent)
    cpu timeout 7200 bash "$root/tangent/probes.sh" 5
    {
      for d in "${decks[@]}"; do for i in {6..13}; do echo "$d $i tan"; done; done
      for sign in p m; do
        for j in {8..24}; do echo "haringvliet01 6 $sign$j"; done
        for j in {28..30}; do echo "haringvliet01 1 $sign$j"; done
      done
    } | cpu timeout 7200 xargs -P 5 -n 3 bash "$root/tangent/probes.sh"
    for e in 16 24; do record "diagnose$e" "$B/score/s0_diagnose" "$L/haringvliet01.0001.swgc" 18 1 "0x1p-$e"; done
    py "$root/tangent/anchored.py"
    ;;
  fd)
    cpu timeout 10800 bash "$root/tangent/forward_fd.sh"
    py "$root/tangent/compare.py" p2
    py "$root/tangent/compare.py" supplemental
    ;;
  reverse)
    record local "$B/score/s0_local" "$L/m1b_surf.0001.swgc"
    for i in {0..7}; do record "pair$i" "$B/score/s0_reverse" "$L/m1b_surf.0001.swgc" "$i"; done
    for d in "${decks[@]}"; do
      if [[ $d != m1b_surf ]]; then
        record "$d.sources" "$B/score/s0_sources" "$L/$d.0001.swgc"
        record "$d.local" "$B/score/s0_local" "$L/$d.0001.swgc"
      fi
      for q in HS HS2 DISSURF; do
        if [[ $d == haringvliet01 && $q == DISSURF ]]; then continue; fi
        record "$d.$q.depth" "$B/score/s0_depth" "$L/$d.0001.swgc" 0 "$q"
      done
    done
    record audit "$B/score/s0_audit" "$L/m1b_roi_surfspot_a.0001.swgc" 10
    py "$root/stage_a/verify.py"
    ;;
  witness)
    py "$root/cuda_witness/sizing.py"
    cpu timeout 7200 bash "$root/cuda_witness/run.sh"
    ;;
  score)
    cpu timeout 480 bash scripts/agent/pre_critic.sh --base main
    py "$root/s0_standalone/summary.py"
    ;;
  *) echo "Usage: bash $0 build|replay|tangent|fd|reverse|witness|score" >&2; exit 2 ;;
esac
bash scripts/agent/disk_check.sh
