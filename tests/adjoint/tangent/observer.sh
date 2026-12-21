#!/usr/bin/env bash
# Standalone second binary. The primary build has no include path to this copy.
set -euo pipefail
source scripts/host.sh
lane="$SWG_DATA/diff-s0-derisk"
out="$lane/r2/observer"
python3 -I -B tests/adjoint/tangent/observe_r2.py "$out"
nvcc -ccbin "$CUDAHOSTCXX" -I"$out" -Itests/adjoint -Isrc -std=c++17 -O3 -DSWG_HAVE_CUDA=1 \
  --generate-code="arch=compute_${SWG_CUDA_ARCH},code=sm_${SWG_CUDA_ARCH}" --fmad=false \
  -Xcompiler=-ffp-contract=off -c src/point/m1pos_exec_cuda.cu -o "$out/observer.o"
