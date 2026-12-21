#!/usr/bin/env bash
# ADR-0009 S3. Run under the lane CPU mask with a clean committed source.
# The same detached source/build paths are used for both forward manifests.
set -euo pipefail
source scripts/host.sh
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
lane=${SWG_ADJ_LANE:-diff-v3-polish}
D="$SWG_DATA/$lane"
export SWG_ADJ_DATA="$D"
B="$D/build/release"
C="$D/build/cpu"
R="$D/receipts"
L="$D/logs"
T="$D/snapshot"
P=tests/adjoint/driver
protocol=HEAD
base=${SWG_ADJ_BASE:-fd44a3ef386e4041dc5893a854be8ce4d09209e6}
sha=$(git rev-parse HEAD)
jobs=${SWG_ADJ_JOBS:-3}
mkdir -p "$D/protocol" "$R" "$L" "$D/lib"
export ADJ_LIB="$B/libswg_adjoint.so"
[[ -z $(git status --porcelain) ]]
disk() {
  bash scripts/agent/disk_check.sh
  [[ $(du -sb "$D" | cut -f1) -le 4294967296 && ! $(find "$D" "$PWD" -name '*.pyc' -print -quit) ]]
}
gpu() {
  local name=$1
  shift
  setsid -w "$SWG_ROOT_MAIN/scripts/gpu_run.sh" --label "$lane" -- timeout 1700 "$@" </dev/null > "$L/$sha.$name" 2>&1 || {
    tail -25 "$L/$sha.$name"
    disk
    return 1
  }
  tail -2 "$L/$sha.$name"
  disk
}
if [[ ${1:-all} == all ]]; then
  [[ ! -e "$T" ]]
  git worktree add --detach "$T" "$base"
  ln -s "$SWG_ROOT_MAIN/external" "$T/external"
  trap 'git worktree remove --force "$T"' EXIT
  gate="$PWD/scripts/gate_adjoint.sh"
  (
    cd "$T"
    bash "$gate" baseline
    git checkout --detach "$sha"
    for phase in build live fd timing summary; do
      bash scripts/gate_adjoint.sh "$phase"
    done
  )
  exit
fi
[[ "$PWD" == "$T" ]] && ! git symbolic-ref -q HEAD || exit 2
trap disk EXIT
case "$1" in
  baseline)
    [[ "$sha" == "$base"* ]]
    gpu base-config cmake --preset cuda -B "$B"
    gpu base-build ninja -C "$B" -j "$jobs" swg_host swg_batch
    gpu baseline python3 -I -B "$(dirname "$0")/../$P/release.py" baseline
    ;;
  build)
    git archive "$protocol" tests/adjoint/g5_lite | tar -x -C "$D/protocol"
    timeout 240 cmake --preset cpu -B "$C" -DCMAKE_PROJECT_swan_gpu_INCLUDE="$PWD/src/adjoint/s1_cpu.cmake" \
      -DSWG_G5_EVAL="$D/protocol/tests/adjoint/g5_lite/g5_eval.cpp"
    timeout 1500 ninja -C "$C" -j "$jobs" swangpu s1_derivatives s1_thresh_shift g5_eval
    gpu configure cmake --preset cuda -B "$B" -DCMAKE_PROJECT_swan_gpu_INCLUDE="$PWD/src/adjoint/adjoint.cmake"
    gpu ptxas ninja -C "$B" -j "$jobs" swg_host swg_batch swg_adjoint
    grep -q 'Compiling entry function' "$L/$sha.ptxas"
    gpu controls ninja -C "$B" -j "$jobs" adj_mixed adj_shift adj_trace adj_trip adj_drop adj_boundary adj_diagnostics s2_cuda s2_narrow
    ;;
  seal)
    # Local dev-host G5-lite only (g5_lite/common.py pins local oracle bbd80445; release.py & stage_b/fixtures.py accept .39 pin 013bcd2f).
    timeout 1600 python3 -I -B "$P/blind.py" seal
    ;;
  cpu)
    timeout 450 python3 -I -B tests/adjoint/pybridge/run_pybridge_gate.py --lane "$lane" \
      --build-dir "$D/build/bridge" --receipt "$R/pybridge.json"
    timeout 1200 python3 -I -B "$P/fixtures.py" "$C/host/swangpu"
    gpu boundary "$B/adj_boundary" "$D/warm.0001.swgc"
    gpu diagnostic bash -ec '"$1" "$2" >"$3"' _ "$B/adj_diagnostics" "$D/warm.0001.swgc" "$R/diagnostic.json"
    timeout 120 python3 -I -B tests/adjoint/g5_lite/test_verifier_mutants.py >"$L/$sha.verifier" 2>&1
    timeout 120 python3 -I -B "$P/recheck.py"
    timeout 300 python3 -I -B "$P/release.py" thresh_shift
    timeout 2200 python3 -I -B "$P/release.py" anchors
    ;;
  live)
    bash scripts/gate_adjoint.sh cpu
    gpu images python3 -I -B "$P/release.py" images
    cp "$B/libswg_adjoint.so.1" "$D/lib/libswg_adjoint.so.1"
    gpu checks python3 -I -B "$P/check.py" batch cases conventions target3 thresh_r reuse
    gpu negative python3 -I -B "$P/negative.py"
    gpu permutations python3 -I -B "$P/release.py" permutations
    for tool in initcheck memcheck racecheck; do
      gpu "spill-$tool" compute-sanitizer --tool "$tool" --error-exitcode 88 python3 -I -B "$P/check.py" spill
      gpu "$tool" compute-sanitizer --tool "$tool" --error-exitcode 88 python3 -I -B "$P/check.py" san
    done
    ;;
  fd)
    gpu B4 python3 -I -B "$P/fd.py"
    ;;
  timing)
    for deck in haringvliet01 m1b_surf m1b_roi_surfspot_a; do
      for b in 8 1; do
        gpu "timing-$deck-$b" taskset -c "$SWG_CPUS_TIMING" python3 -I -B "$P/release.py" speed "$deck" "$b"
      done
    done
    python3 -I -B "$P/release.py" collect
    ;;
  fit)
    for deck in m1b_surf m1b_roi_surfspot_a; do
      for start in start_0 start_1 start_2; do
        gpu "$deck.$start" python3 -I -B "$P/blind.py" fit "$deck" "$start"
      done
    done
    ;;
  cold)
    # Local dev-host G5-lite only (g5_lite/common.py pins local oracle bbd80445; remote .39 runs baseline/build/live/fd/timing/summary).
    timeout 4200 python3 -I -B "$P/blind.py" cold
    ;;
  summary)
    bash scripts/agent/pre_critic.sh --base main | tee "$L/$sha.pre"
    timeout 60 python3 -I -B "$P/test_summary_mutants.py"
    python3 -I -B "$P/summary.py"
    ;;
  *) exit 2 ;;
esac
