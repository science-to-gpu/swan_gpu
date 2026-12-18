#!/usr/bin/env bash
# Portable v2.4.0 M1-POS GEN3 KOMEN (IWIND=3, IWCAP=1) promotion gate wrapper (lane v24-m1pos-komen).
#
# Usage:
#   scripts/gate_v24_komen_promo.sh \
#     --mode <val|release> [--build-cpu <dir>] [--build-cuda <dir>] [--oracle <exe>] [--out <dir>] \
#     [--label <gpu-label>] [--cpus <list>] [--oracle-attest <file>] [--release-phase <auto|preflip|postflip>] \
#     [--allow-dirty]
#   scripts/gate_v24_komen_promo.sh --verify-gate <gate.json> --mode <val|release> [--sha <sha>] [--release-phase <preflip|postflip>] [--allow-dirty]
#   scripts/gate_v24_komen_promo.sh --selftest
set -euo pipefail
export LC_ALL=C
export PYTHONDONTWRITEBYTECODE=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=host.sh
source "$ROOT/scripts/host.sh"

PY="$ROOT/tests/m1pos/test_v24_komen_promo.py"
BUILD_CPU=""
BUILD_CUDA=""
ORACLE=""
ATTEST=""
MODE=""
OUT=""
LABEL="${SWG_GPU_LABEL:-v24-m1pos-komen}"
CPUS="${SWG_CPUS:-}"
PHASE="auto"
SELFTEST=0
VERIFY_GATE=""
VERIFY_SHA=""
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
    --release-phase) PHASE="$2"; shift 2 ;;
    --verify-gate) VERIFY_GATE="$2"; shift 2 ;;
    --sha) VERIFY_SHA="$2"; shift 2 ;;
    --allow-dirty) ALLOW_DIRTY=1; shift ;;
    --selftest) SELFTEST=1; shift ;;
    *) echo "[v24-komen-promo] unknown option: $1" >&2; exit 2 ;;
  esac
done

if [[ "$SELFTEST" == 1 ]]; then
  exec python3 -I -B "$PY" --selftest
fi

if [[ -n "$VERIFY_GATE" ]]; then
  [[ -n "$MODE" ]] || { echo "[v24-komen-promo] --verify-gate requires --mode <val|release>" >&2; exit 2; }
  V_ARGS=(--verify-gate "$VERIFY_GATE" --mode "$MODE" --release-phase "$PHASE")
  if [[ -n "$VERIFY_SHA" ]]; then V_ARGS+=(--sha "$VERIFY_SHA"); fi
  if [[ "$ALLOW_DIRTY" == 1 ]]; then V_ARGS+=(--allow-dirty); fi
  exec python3 -I -B "$PY" "${V_ARGS[@]}"
fi

[[ -n "$MODE" ]] || {
  echo "usage: $0 --mode <val|release> [--build-cpu <dir>] [--build-cuda <dir>] [--oracle <exe>] [--out <dir>]" >&2
  exit 2
}
[[ "$MODE" == "val" || "$MODE" == "release" ]] || { echo "[v24-komen-promo] bad --mode: $MODE" >&2; exit 2; }
[[ "$PHASE" == "auto" || "$PHASE" == "preflip" || "$PHASE" == "postflip" ]] || {
  echo "[v24-komen-promo] bad --release-phase: $PHASE" >&2; exit 2
}
[[ "$LABEL" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "[v24-komen-promo] bad --label: $LABEL" >&2; exit 2; }
[[ -n "$CPUS" ]] || { echo "[v24-komen-promo] missing --cpus and SWG_CPUS is unset" >&2; exit 2; }

if [[ -z "$BUILD_CPU" ]]; then BUILD_CPU="$SWG_DATA/v24-m1pos-komen/build/cpu"; fi
if [[ -z "$BUILD_CUDA" ]]; then BUILD_CUDA="$SWG_DATA/v24-m1pos-komen/build/cuda"; fi
if [[ -z "$ORACLE" ]]; then
  if [[ -x "$ROOT/oracle/build/serial/swan.exe" ]]; then
    ORACLE="$ROOT/oracle/build/serial/swan.exe"
  elif [[ -x "$SWG_ROOT/oracle/build/serial/swan.exe" ]]; then
    ORACLE="$SWG_ROOT/oracle/build/serial/swan.exe"
  fi
fi
if [[ -z "$OUT" ]]; then OUT="$SWG_DATA/v24-m1pos-komen/gate_out_${MODE}"; fi

[[ -d "$BUILD_CPU" ]] || { echo "[v24-komen-promo] missing --build-cpu dir: $BUILD_CPU" >&2; exit 2; }
[[ -d "$BUILD_CUDA" ]] || { echo "[v24-komen-promo] missing --build-cuda dir: $BUILD_CUDA" >&2; exit 2; }
[[ -n "$ORACLE" && -x "$ORACLE" ]] || { echo "[v24-komen-promo] missing executable --oracle: $ORACLE" >&2; exit 2; }

mkdir -p "$OUT"
OUT="$(readlink -m "$OUT")"

# Fail-closed hygiene: remove stale outputs before running anything (E31a).
rm -f -- "$OUT/gate.json" "$OUT/audit_release.json"

# Always run --selftest first so broken scorer logic fails immediately.
python3 -I -B "$PY" --selftest

ATT_ARGS=()
if [[ -n "$ATTEST" ]]; then
  [[ -f "$ATTEST" ]] || { echo "[v24-komen-promo] missing --oracle-attest: $ATTEST" >&2; exit 2; }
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
  --release-phase "$PHASE" \
  --out "$OUT" \
  --label "$LABEL" \
  --cpus "$CPUS" \
  "${ATT_ARGS[@]}" \
  "${DIRTY_ARGS[@]}" || rc=$?

vrc=0
python3 -I -B "$PY" --verify-gate "$OUT/gate.json" --mode "$MODE" --release-phase "$PHASE" --root "$ROOT" --sha "$SHA" "${DIRTY_ARGS[@]}" || vrc=$?

if [[ "$rc" == 0 && "$vrc" == 0 ]]; then
  exit 0
fi
echo "[v24-komen-promo] FAIL (gate rc=$rc, verify rc=$vrc)" >&2
exit 1
