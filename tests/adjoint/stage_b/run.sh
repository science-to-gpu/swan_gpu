#!/usr/bin/env bash
set -euo pipefail
: "${SWG_CPUS:?set lane CPUs}"
source scripts/host.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
D="$SWG_DATA/diff-s1-cpu"
mkdir -p "$D/logs" "$D/receipts"
trap 'bash scripts/agent/disk_check.sh' EXIT
[[ -z "$(git status --porcelain)" ]] || { echo "Commit before scoring" >&2; exit 1; }
if [[ $# == 0 ]]; then
  bash tests/adjoint/stage_b/build.sh
fi
nice -n 19 taskset -c "$SWG_CPUS" timeout 4200 python3 -I -B tests/adjoint/stage_b/gate.py "$@"
