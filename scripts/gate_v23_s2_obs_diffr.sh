#!/usr/bin/env bash
# Portable promotion gate of lane v23-s2-obs-diffr (SWAN_GPU v2.3.0): OBSTACLE (NUMOBS > 0) + DIFFRACTION (IDIFFR = 1)
# on the hosted Stage-2 slice, strict fail-closed release scope (s2_release_admissible, src/s2/s2_case.h).
# Runs unchanged on sm_61 (dev-host) and natively on sm_120 (Wave-2); every host setting comes from scripts/host.sh.
#
# Usage: scripts/gate_v23_s2_obs_diffr.sh --build-cpu <dir> --build-cuda <dir> --oracle <swan.exe> \
#          --mode <val|release> --out <dir> [--allow-dirty] [--skip <step>]...
#   --build-cpu / --build-cuda  configured+built `cpu` / `cuda` presets (val/, val_prod/, host/ subtrees, tests)
#   --oracle                    pristine serial SWAN 41.51 (sha256 must be the pinned bbd80445...)
#   --mode val                  full validation gate (parity CPU+CUDA, capsules/perms/audit, mutants, sanitizers,
#                               release behaviour, negatives, ctest)
#   --mode release              release-binary behaviour only (cubins, release admission/refusal, negatives)
#   --out                       output directory: gate.json (+ transient work/ removed at the end)
# Steps and their pass criteria: tests/s2/test_v23_obs_diffr.py (module docstring). GPU commands go through
# scripts/gpu_run.sh (lock + timeout) inside the driver; run this wrapper as
#   setsid -w scripts/gate_v23_s2_obs_diffr.sh ... < /dev/null
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/scripts/host.sh"
usage() { sed -n '5,13p' "$0" >&2; exit 2; }
BCPU="" BCUDA="" ORACLE="" MODE="" OUT=""
EXTRA=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --build-cpu) BCPU="${2:?}"; shift 2 ;;
    --build-cuda) BCUDA="${2:?}"; shift 2 ;;
    --oracle) ORACLE="${2:?}"; shift 2 ;;
    --mode) MODE="${2:?}"; shift 2 ;;
    --out) OUT="${2:?}"; shift 2 ;;
    --allow-dirty) EXTRA+=(--allow-dirty); shift ;;
    --skip) EXTRA+=(--skip "${2:?}"); shift 2 ;;
    -h|--help) usage ;;
    *) echo "unknown argument: $1" >&2; usage ;;
  esac
done
[[ -n "$BCPU" && -n "$BCUDA" && -n "$ORACLE" && -n "$OUT" ]] || usage
[[ "$MODE" == val || "$MODE" == release ]] || { echo "--mode must be val or release" >&2; exit 2; }
NVCC="${SWG_NVCC:-$(command -v nvcc || echo "${CUDA_HOME:-}/bin/nvcc")}"
CUOBJDUMP="${SWG_CUOBJDUMP:-$(command -v cuobjdump || echo "${CUDA_HOME:-}/bin/cuobjdump")}"
CSAN="${SWG_COMPUTE_SANITIZER:-$(command -v compute-sanitizer || echo "${CUDA_HOME:-}/bin/compute-sanitizer")}"
for t in "$NVCC" "$CUOBJDUMP" "$CSAN"; do [[ -x "$t" ]] || { echo "missing tool $t (scripts/host.sh toolchain)" >&2; exit 2; }; done
mkdir -p "$OUT"
rm -f "$OUT/gate.json"
rc=0
PYTHONDONTWRITEBYTECODE=1 nice -n 19 taskset -c "$SWG_CPUS" python3 -I -B "$ROOT/tests/s2/test_v23_obs_diffr.py" gate \
  --build-cpu "$BCPU" --build-cuda "$BCUDA" --oracle "$ORACLE" --mode "$MODE" --out "$OUT" \
  --gpu-run "$ROOT/scripts/gpu_run.sh" --compute-sanitizer "$CSAN" --nvcc "$NVCC" --cuobjdump "$CUOBJDUMP" \
  ${EXTRA[@]+"${EXTRA[@]}"} || rc=$?
exit "$rc"
