#!/usr/bin/env bash
# Run from the lane, under contract CPU pinning. Reuse exactly the same
# detached source and build paths, including archive member names.
set -euo pipefail
source scripts/host.sh
D="$SWG_DATA/diff-s2-cuda"
T="$D/identity-src"
B="$D/build/identity"
S="$PWD/tests/adjoint/cuda"
[[ ! -e /tmp/swan_gpu_quiet ]] || exit 75
git worktree add --detach "$T" 7eb5cfc
trap 'git worktree remove --force "$T"' EXIT
ln -s "$SWG_ROOT_MAIN/external" "$T/external"
cd "$T"
for phase in before after; do
  if [[ $phase == after ]]; then git checkout --detach 6eb53c8; fi
  [[ -z "$(git status --porcelain --untracked-files=no)" ]]
  cmake --preset cuda -B "$B" -DCMAKE_PROJECT_swan_gpu_INCLUDE="$S/repro.cmake"
  timeout 1800 ninja -C "$B" -j2 swg_host swangpu_val swg_batch
  python3 -I -B "$S/identity.py" "$B" "seeded_$phase"
done
