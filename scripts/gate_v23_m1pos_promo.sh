#!/usr/bin/env bash
# Portable v2.3.0 M1-POS promotion gate wrapper (lane v23-m1pos-nstat-sph):
#   SPHERICAL x IQUAD=2 (DIA) + SPHERICAL x SORDUP (PROPSC=2) + SP-B (NSTATC=1 / DYNDEP+ITFRE / ICOND=4 / PROPSC=3 S&L)
#
# Usage:
#   scripts/gate_v23_m1pos_promo.sh \
#     --build-cpu <dir> --build-cuda <dir> --oracle <exe> --mode <val|release> --out <dir> \
#     [--label <gpu-label>] [--cpus <list>] [--oracle-attest <file>]
#   scripts/gate_v23_m1pos_promo.sh --selftest
set -euo pipefail
export LC_ALL=C
export PYTHONDONTWRITEBYTECODE=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=host.sh
source "$ROOT/scripts/host.sh"

PY="$ROOT/tests/m1pos/test_v23_m1pos_promo.py"
BUILD_CPU=""
BUILD_CUDA=""
ORACLE=""
ATTEST=""
MODE=""
OUT=""
LABEL="${SWG_GPU_LABEL:-v23-m1pos-nstat-sph}"
CPUS="${SWG_CPUS:-}"
SELFTEST=0
ALLOW_DIRTY=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --build-cpu) BUILD_CPU="$2"; shift 2 ;;
    --build-cuda) BUILD_CUDA="$2"; shift 2 ;;
    --oracle) ORACLE="$2"; shift 2 ;;
    --oracle-attest) ATTEST="$2"; shift 2 ;;
    --mode) MODE="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --label) LABEL="$2"; shift 2 ;;
    --cpus) CPUS="$2"; shift 2 ;;
    --allow-dirty) ALLOW_DIRTY=1; shift ;;
    --selftest) SELFTEST=1; shift ;;
    *) echo "[v23-m1pos-promo] unknown option: $1" >&2; exit 2 ;;
  esac
done

if [[ "$SELFTEST" == 1 ]]; then
  exec python3 -I -B "$PY" --selftest
fi

[[ -n "$BUILD_CPU" && -n "$BUILD_CUDA" && -n "$ORACLE" && -n "$MODE" && -n "$OUT" ]] || {
  echo "usage: $0 --build-cpu <dir> --build-cuda <dir> --oracle <exe> --mode <val|release> --out <dir> [--label L] [--cpus C] [--oracle-attest F]" >&2
  exit 2
}
[[ -n "$CPUS" ]] || { echo "[v23-m1pos-promo] missing --cpus and SWG_CPUS is unset (source scripts/host.sh or pass --cpus)" >&2; exit 2; }
[[ "$MODE" == "val" || "$MODE" == "release" ]] || { echo "[v23-m1pos-promo] bad --mode: $MODE" >&2; exit 2; }
[[ "$LABEL" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "[v23-m1pos-promo] bad --label: $LABEL" >&2; exit 2; }
[[ -d "$BUILD_CPU" ]] || { echo "[v23-m1pos-promo] missing --build-cpu dir: $BUILD_CPU" >&2; exit 2; }
[[ -d "$BUILD_CUDA" ]] || { echo "[v23-m1pos-promo] missing --build-cuda dir: $BUILD_CUDA" >&2; exit 2; }
[[ -x "$ORACLE" ]] || { echo "[v23-m1pos-promo] missing executable --oracle: $ORACLE" >&2; exit 2; }

mkdir -p "$OUT"
OUT="$(readlink -m "$OUT")"

# Fail-closed hygiene: remove stale gate.json and audit_release.json before running anything (E31 a).
rm -f -- "$OUT/gate.json" "$OUT/audit_release.json"

# Always run --selftest first so broken scorer logic fails immediately.
python3 -I -B "$PY" --selftest

ATT_ARGS=()
if [[ -n "$ATTEST" ]]; then
  [[ -f "$ATTEST" ]] || { echo "[v23-m1pos-promo] missing --oracle-attest: $ATTEST" >&2; exit 2; }
  ATT_ARGS=(--oracle-attest "$ATTEST")
fi
DIRTY_ARGS=()
if [[ "$ALLOW_DIRTY" == 1 ]]; then
  DIRTY_ARGS=(--allow-dirty)
fi
SHA="$(git -C "$ROOT" rev-parse HEAD)"

rc=0
python3 -I -B "$PY" \
  --root "$ROOT" \
  --build-cpu "$BUILD_CPU" \
  --build-cuda "$BUILD_CUDA" \
  --oracle "$ORACLE" \
  --mode "$MODE" \
  --out "$OUT" \
  --label "$LABEL" \
  --cpus "$CPUS" \
  "${ATT_ARGS[@]}" \
  "${DIRTY_ARGS[@]}" || rc=$?

vrc=0
python3 -I -B "$PY" --verify-gate "$OUT/gate.json" --mode "$MODE" --sha "$SHA" "${DIRTY_ARGS[@]}" || vrc=$?

if [[ "$rc" == 0 && "$vrc" == 0 ]]; then
  exit 0
fi
echo "[v23-m1pos-promo] FAIL (gate rc=$rc, verify rc=$vrc)" >&2
exit 1
