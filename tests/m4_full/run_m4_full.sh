#!/usr/bin/env bash
# Lane m4-curv-currents-prep gate driver (CPU only, zero GPU commands): curvilinear OPTG=3 + ambient current ICUR=1.
#
# Usage: tests/m4_full/run_m4_full.sh [--build-only | --unit-only] [--adopt] [case ...]
#   (default cases: the six m4_curv_* / m4_curr_* fixtures)
#
# Steps (each logged under $OUT/logs, results in $OUT/gate.json):
#   1. build   host test with  g++ -std=c++17 -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Werror -ffp-contract=off
#              CUDA compile proof (cuda_smoke.cu, COMPILE ONLY, never launched):
#              nvcc -arch=sm_$SWG_CUDA_ARCH --fmad=false -Werror all-warnings -Xptxas=-warn-spills,-warn-lmem-usage,-Werror
#   2. unit    test_curv_curr --unit                                  (V0, bit-exact transcriptions)
#   3. oracle  per case: pinned serial SWAN 41.51 (oracle/build/serial) + instrumented twin (oracle/build/inst,
#              savepoints SWG_SP_EVERY) -> inst == serial byte parity of the bit-preserving outputs ->
#              test_curv_curr --oracle (0 mismatches, branch witnesses, live mutants killed) -> scratch deleted
#              --adopt: record the serial run as the case.json reference (oracle/tools/caseman.py adopt; refuses
#              to change an existing reference)
# Disk: generate -> check -> delete per case; only small JSONs and logs stay ($OUT <= a few MiB).
set -euo pipefail
export LC_ALL=C
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
source "$ROOT/scripts/host.sh"   # $SWG_DATA, $SWG_CPUS, $SWG_CUDA_ARCH, toolchain; refuses while the owner pause is set
LANE=m4-curv-currents-prep
OUT="${SWG_M4_OUT:-$SWG_DATA/$LANE/m4_full}"
PY="${SWG_PY:-python3}"
MODE=all
ADOPT=0
CASES=()
for a in "$@"; do
  case "$a" in
    --build-only) MODE=build ;;
    --unit-only) MODE=unit ;;
    --adopt) ADOPT=1 ;;
    -*) echo "[m4_full] unknown option $a" >&2; exit 2 ;;
    *) CASES+=("$a") ;;
  esac
done
[[ ${#CASES[@]} -gt 0 ]] || CASES=(m4_curv_cart_prop m4_curv_cart_fullphys m4_curv_sph_fullphys m4_curr_opposing m4_curr_oblique_fullphys m4_curr_curv)

mkdir -p "$OUT/build" "$OUT/logs" "$OUT/results"
RUNS="$OUT/runs"
CPU=(nice -n 19 taskset -c "$SWG_CPUS")
BIN="$OUT/build/test_curv_curr"
STEPS="$OUT/steps.tsv"
: > "$STEPS"
step() { echo -e "$1\t$2" >> "$STEPS"; echo "[m4_full] $1 rc=$2"; }
# delete one scratch run directory of this driver: exact, asserted path only (AGENTS.md disk rule)
del_run() {
  case "$1" in
    "$RUNS"/m4_cur[rv]_*-serial | "$RUNS"/m4_cur[rv]_*-inst) [[ -d "$1" ]] && rm -r -- "$1" ;;
    *) echo "[m4_full] refusing to delete $1" >&2; return 1 ;;
  esac
  return 0
}

# ---- 1. build --------------------------------------------------------------------------------------------------------
CXX="${CXX:-g++}"
STRICT=(-std=c++17 -O2 -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Werror -ffp-contract=off -fno-fast-math -I"$ROOT/src")
rc=0
"${CPU[@]}" "$CXX" -std=c++17 -O2 -Wall -Wextra -Werror -I"$ROOT/src" -c "$ROOT/src/point/swgsp.cpp" -o "$OUT/build/swgsp.o" \
  > "$OUT/logs/build_swgsp.log" 2>&1 || rc=$?
step build_swgsp "$rc"; [[ $rc -eq 0 ]] || exit 1
for h in phys/curvilinear.h phys/currents.h; do   # each header self-contained under the strict flag set
  rc=0
  echo "#include \"$h\"" | "${CPU[@]}" "$CXX" "${STRICT[@]}" -x c++ -fsyntax-only - > "$OUT/logs/hdr_${h//\//_}.log" 2>&1 || rc=$?
  step "hdr_${h//\//_}" "$rc"; [[ $rc -eq 0 ]] || exit 1
done
rc=0
"${CPU[@]}" "$CXX" "${STRICT[@]}" "$ROOT/tests/m4_full/test_curv_curr.cpp" "$OUT/build/swgsp.o" -o "$BIN" > "$OUT/logs/build_test.log" 2>&1 || rc=$?
step build_test "$rc"; [[ $rc -eq 0 ]] || exit 1
if command -v nvcc > /dev/null 2>&1; then
  rc=0
  "${CPU[@]}" nvcc -std=c++17 -O3 -arch="sm_${SWG_CUDA_ARCH}" --fmad=false -Werror all-warnings \
    -Xptxas=-v,-warn-spills,-warn-lmem-usage,-Werror -I"$ROOT/src" -c "$ROOT/tests/m4_full/cuda_smoke.cu" \
    -o "$OUT/build/cuda_smoke.o" > "$OUT/logs/build_cuda.log" 2>&1 || rc=$?
  step build_cuda_smoke "$rc"; [[ $rc -eq 0 ]] || exit 1   # ptxas -warn-spills,-Werror: any spill is an error
else
  step build_cuda_smoke_skipped_no_nvcc 1; exit 1
fi
[[ $MODE == build ]] && exit 0

# ---- 2. unit ---------------------------------------------------------------------------------------------------------
rc=0
"${CPU[@]}" "$BIN" --unit > "$OUT/logs/unit.log" 2>&1 || rc=$?
step unit "$rc"; [[ $rc -eq 0 ]] || { cat "$OUT/logs/unit.log"; exit 1; }
[[ $MODE == unit ]] && exit 0

# ---- 3. oracle -------------------------------------------------------------------------------------------------------
for v in serial inst; do
  [[ -x "$ROOT/oracle/build/$v/swan.exe" ]] || { echo "[m4_full] oracle variant '$v' missing: scripts/build_oracle.sh $v" >&2; exit 2; }
done
fail=0
for c in "${CASES[@]}"; do
  rm -f -- "$OUT/results/$c.json"   # no resume: a case is ~5 s; a stale result never counts
  sdir="$RUNS/$c-serial"; idir="$RUNS/$c-inst"; spf="$RUNS/$c.swgsp"
  del_run "$sdir"; del_run "$idir"
  rm -f -- "$spf"
  mkdir -p "$RUNS"
  rc=0; SWG_RUN_ROOT="$RUNS" "$ROOT/scripts/run_case.sh" "$c" serial "$sdir" > "$OUT/logs/$c.serial.log" 2>&1 || rc=$?
  step "serial_$c" "$rc"; if [[ $rc -ne 0 ]]; then fail=1; continue; fi
  rc=0; SWG_RUN_ROOT="$RUNS" SWG_SP_FILE="$spf" SWG_SP_EVERY="${SWG_M4_SP_EVERY:-5}" SWG_SP_PT_ITERS=1:2 SWG_SP_VISIT=none \
    "$ROOT/scripts/run_case.sh" "$c" inst "$idir" > "$OUT/logs/$c.inst.log" 2>&1 || rc=$?
  step "inst_$c" "$rc"; if [[ $rc -ne 0 ]]; then fail=1; continue; fi
  rc=0   # an instrumented oracle counts only when it reproduces the reference byte for byte (AGENTS.md §3)
  for o in swg_final.hot "$c.mat"; do cmp -s "$sdir/$o" "$idir/$o" || rc=1; done
  step "parity_$c" "$rc"; if [[ $rc -ne 0 ]]; then fail=1; continue; fi
  grd="$ROOT/tests/cases/$c/$c.grd"; [[ -f "$grd" ]] || grd="-"
  rc=0; "${CPU[@]}" "$BIN" --oracle "$c" "$spf" "$grd" "$OUT/results/$c.json" > "$OUT/logs/$c.compare.log" 2>&1 || rc=$?
  step "compare_$c" "$rc"; cat "$OUT/logs/$c.compare.log"
  if [[ $rc -ne 0 ]]; then fail=1; rm -f -- "$spf"; continue; fi
  if [[ $ADOPT -eq 1 ]]; then
    rc=0; "$PY" "$ROOT/oracle/tools/caseman.py" adopt "$c" "$sdir" > "$OUT/logs/$c.adopt.log" 2>&1 || rc=$?
    step "adopt_$c" "$rc"; [[ $rc -eq 0 ]] || fail=1
  fi
  cp "$sdir/run.json" "$OUT/results/$c.serial.run.json"
  cp "$idir/run.json" "$OUT/results/$c.inst.run.json"
  del_run "$sdir"; del_run "$idir"; rm -f -- "$spf"
  step "case_$c" 0
done
rc=0
"$PY" - "$ROOT" "$OUT" "${CASES[@]}" <<'EOF' || rc=$?
import json, os, sys
root, out, cases = sys.argv[1], sys.argv[2], sys.argv[3:]
sys.path.insert(0, os.path.join(root, "tests", "lib"))
import swg_evidence
res = {}
for c in cases:
    p = os.path.join(out, "results", c + ".json")
    res[c] = swg_evidence.load_strict(p) if os.path.exists(p) else {"pass": False, "missing": True}
ok = all(r.get("pass") is True for r in res.values())
with open(os.path.join(out, "gate.json"), "w") as f:
    json.dump({"lane": "m4-curv-currents-prep", "pass": ok, "cases": res}, f, indent=1)
print("[m4_full] gate", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
EOF
[[ $fail -eq 0 && $rc -eq 0 ]] || exit 1
