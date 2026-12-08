#!/usr/bin/env bash
# Builds the card-constant microbenchmark `roofbench` ahead of time, native code only (no PTX), for the
# architectures in $SWG_CUDA_ARCH (scripts/host.sh; a list "A;B" is allowed), and compile-checks the same
# sources for the newest architecture the toolkit knows (ADR-0003 §3.2: modern targets always compile).
# Usage: tools/roof/build.sh [--out DIR]      default DIR = $SWG_DATA/m0-roof/build
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
source "$ROOT/scripts/host.sh"
OUT="$SWG_DATA/m0-roof/build"
[[ "${1:-}" == --out ]] && OUT="$2"
SRC="$ROOT/tools/roof"
NVCC="${CUDA_HOME:+$CUDA_HOME/bin/}nvcc"
command -v "$NVCC" > /dev/null || { echo "[roof/build] nvcc not found (scripts/host.sh -> SWG_ENV)" >&2; exit 1; }
[[ "$SWG_CUDA_ARCH" =~ ^[0-9]+(\;[0-9]+)*$ ]] || { echo "[roof/build] SWG_CUDA_ARCH must be a number or a ;-list, got '$SWG_CUDA_ARCH'" >&2; exit 1; }
mkdir -p "$OUT"
GEN=()
IFS=';' read -r -a ARCHS <<< "$SWG_CUDA_ARCH"
for a in "${ARCHS[@]}"; do GEN+=(-gencode "arch=compute_$a,code=sm_$a"); done
COMMON=(-O3 -std=c++17 -Wno-deprecated-gpu-targets -Xcompiler -ffp-contract=off -I "$SRC")
[[ -n "${CUDAHOSTCXX:-}" ]] && COMMON+=(-ccbin "$CUDAHOSTCXX")
COMMIT="$(git -C "$ROOT" rev-parse --short=12 HEAD 2>/dev/null || echo nogit)"
[[ -n "$(git -C "$ROOT" status --porcelain -- tools/roof 2>/dev/null)" ]] && COMMIT="$COMMIT+dirty"
INFO="commit $COMMIT; nvcc $("$NVCC" --version | sed -n 's/.*release \([0-9.]*\).*/\1/p'); native sm_${SWG_CUDA_ARCH//;/,sm_}; strict --fmad=false (mix also --fmad=true)"
build() {  # build <dir> <gencode args...>
  local d="$1"; shift
  nice -n 19 taskset -c "$SWG_CPUS" "$NVCC" "${COMMON[@]}" "$@" --fmad=false -DROOF_MIX_NS=roofmix_strict -c "$SRC/roofmix.cu" -o "$d/roofmix_strict.o"
  nice -n 19 taskset -c "$SWG_CPUS" "$NVCC" "${COMMON[@]}" "$@" --fmad=true -DROOF_MIX_NS=roofmix_fma -c "$SRC/roofmix.cu" -o "$d/roofmix_fma.o"
  nice -n 19 taskset -c "$SWG_CPUS" "$NVCC" "${COMMON[@]}" "$@" --fmad=false "-DROOF_BUILD_INFO=\"$INFO\"" -c "$SRC/roofbench.cu" -o "$d/roofbench.o"
}
t0=$(date +%s.%N)
build "$OUT" "${GEN[@]}"
nice -n 19 taskset -c "$SWG_CPUS" "$NVCC" "${COMMON[@]}" "${GEN[@]}" "$OUT/roofbench.o" "$OUT/roofmix_strict.o" "$OUT/roofmix_fma.o" -o "$OUT/roofbench"
# native code only: the executable must not carry PTX
if command -v cuobjdump > /dev/null && cuobjdump -lptx "$OUT/roofbench" 2> /dev/null | grep -q 'PTX file'; then
  echo "[roof/build] executable contains PTX" >&2; exit 1
fi
# portability: the newest architecture of this toolkit must compile from the same sources
NEWEST="$("$NVCC" --list-gpu-code 2> /dev/null | sed -n 's/^sm_\([0-9]*\)$/\1/p' | sort -n | tail -1)"
PORT="not checked"
if [[ -n "$NEWEST" ]]; then
  mkdir -p "$OUT/portcheck"
  build "$OUT/portcheck" -gencode "arch=compute_$NEWEST,code=sm_$NEWEST"
  PORT="sm_$NEWEST objects compiled"
  rm -f -- "$OUT/portcheck/roofmix_strict.o" "$OUT/portcheck/roofmix_fma.o" "$OUT/portcheck/roofbench.o"
  rmdir -- "$OUT/portcheck"
fi
t1=$(date +%s.%N)
printf '{"commit": "%s", "info": "%s", "portability_check": "%s", "build_seconds": %.1f}\n' "$COMMIT" "$INFO" "$PORT" "$(awk -v a="$t0" -v b="$t1" 'BEGIN{print b-a}')" > "$OUT/build.json"
echo "[roof/build] $OUT/roofbench  ($INFO; $PORT)"
