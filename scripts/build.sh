#!/usr/bin/env bash
# One-command build: scripts/build.sh <cpu|cpu-asan|cuda|debug> [--clean] [--test]
# Configures and builds the preset into build/<preset> (libswg, swg-replay, tests, hosted swangpu),
# prints the wall time of the build and writes it to build/<preset>/build_time.json.
# Toolchain, CPU pinning and the CUDA architecture come from scripts/host.sh.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PRESET="${1:-}"; shift || true
case "$PRESET" in cpu|cpu-asan|cuda|debug) ;; *) echo "usage: build.sh <cpu|cpu-asan|cuda|debug> [--clean] [--test]" >&2; exit 2 ;; esac
CLEAN=0; TEST=0
for a in "$@"; do case "$a" in --clean) CLEAN=1 ;; --test) TEST=1 ;; *) echo "unknown option $a" >&2; exit 2 ;; esac; done

source "$ROOT/scripts/host.sh"   # toolchain (cmake, ninja, compilers, CUDA) + SWG_CPUS + SWG_CUDA_ARCH
command -v cmake > /dev/null && command -v ninja > /dev/null || { echo "need cmake+ninja (scripts/host.sh → SWG_ENV)" >&2; exit 1; }
cd "$ROOT"
B="$ROOT/build/$PRESET"
if [[ "$CLEAN" == 1 ]]; then rm -rf -- "$ROOT/build/$PRESET"; fi
t0=$(date +%s.%N)
cmake --preset "$PRESET" > /dev/null
nice -n 19 taskset -c "$SWG_CPUS" cmake --build --preset "$PRESET" -j 4
t1=$(date +%s.%N)
secs=$(LC_ALL=C awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.1f", b-a}')
printf '{"preset":"%s","clean":%s,"build_seconds":%s,"commit":"%s"}\n' "$PRESET" \
  "$([[ $CLEAN == 1 ]] && echo true || echo false)" "$secs" "$(git rev-parse --short=12 HEAD 2>/dev/null || echo nogit)" > "$B/build_time.json"
echo "[build] $PRESET built in ${secs}s → $B"
if [[ "$TEST" == 1 ]]; then SWG_BACKEND=cpu ctest --preset "$PRESET"; fi
