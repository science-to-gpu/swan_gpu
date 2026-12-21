#!/usr/bin/env bash
# Run under the contract CPU affinity/niceness. Offline compilation only.
set -euo pipefail
source scripts/host.sh
L="$SWG_DATA/diff-s0-derisk"
d=tests/adjoint/cuda_witness
cd "$L/build/gpu"
src="$OLDPWD/$d"
flags=(-std=c++17 -I"$OLDPWD/src" -I"$OLDPWD/tests/adjoint" -I"$CUDA_HOME/targets/$(uname -m)-linux/include"
       -DSWG_HAVE_CUDA=1 -DSWG_VALIDATED_CUDA_ARCHS_OK=1)
nvcc -ccbin "$CUDAHOSTCXX" "${flags[@]}" -O3 --fmad=false --expt-extended-lambda \
  --generate-code="arch=compute_${SWG_CUDA_ARCH},code=sm_${SWG_CUDA_ARCH}" \
  -Xptxas=-v,-warn-spills,-warn-lmem-usage,-Werror -Xcompiler=-ffp-contract=off \
  -c "$src/witness.cu" -o witness.o 2>"$L/logs/ptxas"
[[ ${1:-} != kernel ]] || exit 0
"$CUDAHOSTCXX" "${flags[@]}" -O3 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off \
  -DSWG_BUILD_ID="\"$(git -C "$OLDPWD" rev-parse HEAD)\"" "$src/runner.cpp" witness.o libswgcore.a \
  -L"$CUDA_HOME/lib" -lcudart -ldl -lrt -o s0_witness
