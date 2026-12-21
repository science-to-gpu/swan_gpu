#!/usr/bin/env bash
# Run under nice/taskset on the contract CPU set. One process per trajectory.
set -euo pipefail
source scripts/host.sh
lane="$SWG_DATA/diff-s0-derisk"
bin="$lane/build/strict/s0_probe"
mkdir -p "$lane/probes"
item() {
  local deck=$1 i=$2 h=$3 k=15 out step
  [[ "$deck" != haringvliet01 ]] || k=18
  out="$lane/probes/$deck.$i.$h.json"
  step=tan
  if [[ "$h" != tan ]]; then
    step="0x1p-${h#?}"
    [[ "$h" != m* ]] || step="-$step"
  fi
  if [[ -s "$out" && "$out" -nt "$bin" ]]; then return; fi
  [[ ! -e "$SWG_DATA/PAUSE" ]] || exit 75
  timeout 600 "$bin" "$lane/$deck.0001.swgc" "$k" "$i" "$step" >"$out.tmp"
  mv "$out.tmp" "$out"
}
if [[ $# == 3 ]]; then item "$@"; exit; fi
decks=(m1b_surf m1b_roi_surfspot_a haringvliet01)
{
  for i in 1 0 2 3 4 5; do
    for d in "${decks[@]}"; do echo "$d $i tan"; done
    if [[ $i == 1 ]]; then
      for j in 12 13 14 15 16; do
        for d in "${decks[@]}"; do echo "$d 1 p$j"; echo "$d 1 m$j"; done
      done
    fi
  done
  for j in {8..11} {17..24}; do
    for d in "${decks[@]}"; do echo "$d 1 p$j"; echo "$d 1 m$j"; done
  done
} | xargs -P "${1:-3}" -n 3 bash "$0"
