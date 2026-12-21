#!/usr/bin/env bash
# One queue ticket per direction. Never hold the lock between receipts.
set -euo pipefail
export SWG_CPUS="3,4,5,9,10,11" SWG_CPUS_TIMING="3,4"
source scripts/host.sh
L="$SWG_DATA/diff-s0-derisk"
bin="$L/build/gpu/s0_forward_fd"
mkdir -p "$L/fd"
for i in center 1 2 3 0 6 7 8 9 10 11 12 13; do
  for d in m1b_surf m1b_roi_surfspot_a haringvliet01; do
    k=15
    [[ $d != haringvliet01 ]] || k=18
    out="$L/fd/$d.$i.jsonl"
    if [[ -s "$out" && "$out" -nt "$bin" ]]; then continue; fi
    [[ ! -e "$SWG_DATA/PAUSE" ]] || exit 75
    if [[ $i == center ]]; then args=(1 0 0); else args=("$i" 3 16); fi
    echo "$d $i"
    setsid -w scripts/gpu_run.sh --label diff-s0-derisk -- nice -n 19 taskset -c "$SWG_CPUS" \
      timeout 600 "$bin" "$L/$d.0001.swgc" "$k" "${args[@]}" cuda </dev/null >"$out.tmp"
    mv "$out.tmp" "$out"
  done
done
bash scripts/agent/disk_check.sh
