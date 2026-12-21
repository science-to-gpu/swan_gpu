#!/usr/bin/env bash
set -euo pipefail
export SWG_CPUS="3,4,5,9,10,11" SWG_CPUS_TIMING="3,4"
source scripts/host.sh
L="$SWG_DATA/diff-s0-derisk"
bin="$L/build/gpu/s0_witness"
locked() {
  setsid -w scripts/gpu_run.sh --label diff-s0-derisk -- nice -n 19 taskset -c "$SWG_CPUS" \
      timeout 900 "$@" </dev/null
}
run() {
  local deck=$1 mode=$2 arg=$3 out="$L/receipts/$1.$2"
  locked "$bin" "$L/$deck.0001.swgc" "$mode" "$arg" >"$out.tmp"
  mv "$out.tmp" "$out.json"
}
for tool in memcheck racecheck; do
  log="$L/logs/$tool"
  locked compute-sanitizer --tool "$tool" --error-exitcode 83 --log-file "$log" \
      "$bin" "$L/m1b_surf.0001.swgc" run 1 >"$L/receipts/$tool.json"
  grep -E 'ERROR SUMMARY: 0 errors|RACECHECK SUMMARY: 0 hazards displayed' "$log"
done
run m1b_surf run 20
run haringvliet01 plan 1
run sizing plan 8
bash scripts/agent/disk_check.sh
