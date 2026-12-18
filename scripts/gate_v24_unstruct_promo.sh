#!/usr/bin/env bash
# Portable promotion gate of lane v24-unstruct-promo (SWAN_GPU v2.4.0): the OPTG=5 unstructured-mesh slice
# (UnstructSession) under its airtight release scope (unstruct_release_admissible, src/unstruct/unstruct_case.h) with the
# official TU Delft Haringvliet mesh f32harin bit-exact and timed. Runs unchanged on sm_61 (dev-host) and natively on
# sm_120 (Wave-2); every host setting comes from scripts/host.sh.
#
# Usage: scripts/gate_v24_unstruct_promo.sh --build-cpu <dir> --build-cuda <dir> --oracle <swan.exe> \
#          --mode <val|release> [--pre-flip] --out <dir> [--allow-dirty] [--skip <step>]...
#   --build-cpu / --build-cuda  configured+built `cpu` / `cuda` presets (val/, val_prod/, host/ subtrees, tests)
#   --oracle                    pristine serial SWAN 41.51 (sha256 must be the pinned bbd80445...)
#   --mode val                  full validation gate (cubins, parity CPU+CUDA, capsules/perms/mutants/release-scope replay,
#                               sanitizers, f32harin timing, release behaviour, negatives, ctest)
#   --mode release --pre-flip   Wave-1: grid.type=unstructured still gpu-implemented, release binaries refuse every deck
#   --mode release              Wave-2 (after the flip): non-vacuous release admission of every in-scope deck
#   --out                       output directory: gate.json (+ transient work/ removed at the end)
#   --external-lock             the caller holds the machine GPU lock for the whole gate (run INSIDE
#                               scripts/gpu_run.sh --label <lane> -- ...): every inner gpu_run.sh call re-verifies the
#                               ancestor's flock via SWG_GPU_LOCK_EXTERNAL_PROOF (one FIFO slot instead of one per command)
# Steps and their pass criteria: tests/unstruct/test_v24_unstruct_promo.py (module docstring). GPU commands go through
# scripts/gpu_run.sh (lock + timeout) inside the driver; run this wrapper as
#   setsid -w scripts/gate_v24_unstruct_promo.sh ... < /dev/null
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/scripts/host.sh"
usage() { sed -n '7,18p' "$0" >&2; exit 2; }
BCPU="" BCUDA="" ORACLE="" MODE="" OUT="" EXTLOCK=0
EXTRA=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --build-cpu) BCPU="${2:?}"; shift 2 ;;
    --build-cuda) BCUDA="${2:?}"; shift 2 ;;
    --oracle) ORACLE="${2:?}"; shift 2 ;;
    --mode) MODE="${2:?}"; shift 2 ;;
    --pre-flip) EXTRA+=(--pre-flip); shift ;;
    --out) OUT="${2:?}"; shift 2 ;;
    --allow-dirty) EXTRA+=(--allow-dirty); shift ;;
    --external-lock) EXTLOCK=1; shift ;;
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
unset SWG_GPU_LOCK_EXTERNAL_PROOF
if [[ "$EXTLOCK" == 1 ]]; then
  pr="$("$ROOT/scripts/gpu_run.sh" --external-proof)" || {
    echo "--external-lock: no ancestor holds the GPU lock (run inside scripts/gpu_run.sh --label <lane> -- ...)" >&2; exit 2; }
  export SWG_GPU_LOCK_EXTERNAL_PROOF="$pr"
  echo "[v24-gate] GPU lock held by ancestor: $pr" >&2
fi
mkdir -p "$OUT"
rm -f "$OUT/gate.json"
rc=0
PYTHONDONTWRITEBYTECODE=1 nice -n 19 taskset -c "$SWG_CPUS" python3 -I -B "$ROOT/tests/unstruct/test_v24_unstruct_promo.py" \
  gate --build-cpu "$BCPU" --build-cuda "$BCUDA" --oracle "$ORACLE" --mode "$MODE" --out "$OUT" \
  --gpu-run "$ROOT/scripts/gpu_run.sh" --compute-sanitizer "$CSAN" --nvcc "$NVCC" --cuobjdump "$CUOBJDUMP" \
  ${EXTRA[@]+"${EXTRA[@]}"} || rc=$?
exit "$rc"
