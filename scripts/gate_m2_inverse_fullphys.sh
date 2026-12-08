#!/usr/bin/env bash
# Pre-registered gate of lane m2-inverse-fullphys (dev-record): the full-physics (M1-POS)
# inverse batch src/batch/batch_fullphys.{h,cpp} (validation engine swgbatch_fp; never linked into libswg_batch.so)
# vs pristine serial SWAN 41.51 (cmake/oracle_pin.txt), bit for bit.
#
# Usage (from a detached clean checkout at the commit under test):
#   scripts/gate_m2_inverse_fullphys.sh [--out <gate.json>] [--work <dir>] [--oracle-cache <work dir>] [--allow-dirty]
#   scripts/gate_m2_inverse_fullphys.sh --lptx-selftest [<elf>...]   (S2 PTX-count self-test only; no build, no GPU)
#
#   S0  clean checkout, pinned serial oracle
#   S1  builds: cpu (swangpu, batch_fp_tool[_val], batch_unit, swg_batch), cpu-asan (batch_fp_tool, batch_unit),
#       cuda (batch_fp_tool[_val], batch_unit, swg_batch)
#   S2  static: libswg_batch.so holds no full-physics engine / device-staging symbol (release isolation by linkage), exports unchanged;
#       release batch_fp_tool reports mutants_compiled = false, batch_fp_tool_val true; 0 PTX in the batch tool; every
#       device function of the tool STACK 0 / LOCAL 0; 0 PTX in libswg_batch.so (cuobjdump stdout / stderr kept apart,
#       rc checked, only '^PTX file' lines counted; self-tested by --lptx-selftest from gate_m2fp.py selftest)
#   S3  coastal regression (after S5: needs the coastal control capsule): batch_unit cpu-asan + cuda with --capsule
#       fix_coastal (lane m2-inverse-engine units U1-U7 + U6b: set_boundary slot / oversized MDC / MSC refused before the
#       descriptor validator, Sol r1 #1), every check in unit_<k>.json
#   S4  ASan + UBSan: batch_fp_tool (cpu-asan) on FIX-WD-5, plan `asan` of gate_m2fp.py: create, update, fresh, 6 rollback
#       probes, custom boundary + 7 set_boundary probes (incl. oversized MDC / MSC, slot range, NULL), cold + RESET_FROM
#       solves, ROI, 2 allocation-failure sweeps of update_bathymetry (Sol r1 #3); verdict from the raw receipts
#   S5  oracle prep (tests/batch/gate_m2fp.py prep): serial SWAN 41.51 hotfiles + PRINT + BLOCK .mat of 34 decks (har 8 +
#       2 warm, nest 4, fix 8 + 1 warm, mart 2; DISSURF subset har / nest / fix x2 / mart x2; custom boundary har, fix x2 +
#       1 warm) and dispatch-entry capsules; a record (same-work resume or --oracle-cache) is reused ONLY when its input
#       identity (sha256 of every staged input file incl. wind / boundary / spectral inputs and the warm source hotfile,
#       oracle pin files; swangpu for capsules) and its artifacts hash-match (Sol r1 #5)
#   S6  engine runs (cpu direct, cuda through gpu_run.sh) + per-run check vs the oracle (AC2 == hotfile bitwise,
#       iterations and accuracy log == PRINT, ROI 12 fields + wet mask == BLOCK .mat bitwise, fresh tables + task geometry
#       + schedule == variant capsule build, rollback / set_boundary probe CRCs, allocation-failure sweeps, custom boundary
#       rows non-vacuous, arena <= budget)
#   S7  mutants (batch_fp_tool_val): 7 killed by their registered completed comparison (rc 0), 4 controls pass; release
#       isolation run
#   S8  profiles: exact executor budget + exact capacity at 11 / 32 GiB of the 5 Tenerife profiles; budget-driven tiling
#       (FIX B=8, MART B=4, MEDA / PORI B=2 distinct cases): multi-tile == one tile per partition, SHA-256 of AC2 + ROI
#   S9  score (re-derived from the raw receipts; static, units, ASan, checkout included) + scorer selftest (21 Sol r1
#       probes + forgeries + cache probes), oracle / capsule data deleted, disk check
set -euo pipefail
export LC_ALL=C

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/scripts/host.sh"

# S2 PTX count (Neon Pass-3 Class A): stdout and stderr of cuobjdump are NEVER merged. A 0-PTX ELF prints
# "cuobjdump info    : No PTX file found to extract ..." on stderr (rc 0); a PTX file is a stdout line that STARTS with
# "PTX file" ("PTX file    1: x.sm_61.ptx"). cuobjdump rc != 0 is a failure before anything is counted.
lptx_count() {  # lptx_count <elf> <stdout file> <stderr file>: prints the number of PTX files; returns 1 if cuobjdump failed
  local rc=0
  cuobjdump -lptx "$1" > "$2" 2> "$3" || rc=$?
  [[ "$rc" == 0 ]] || { echo "[S2] cuobjdump -lptx $1: rc $rc" >&2; return 1; }
  grep -c '^PTX file' "$2" || true
}
# permanent self-test of lptx_count (run by `gate_m2fp.py selftest`): a stub cuobjdump on PATH replays the real tool's
# stdout / stderr / rc shapes; every <elf> argument (the release objects) is then counted with the real cuobjdump and must
# hold 0 PTX files. One JSON object per probe on stdout; exit 0 iff every probe gave its expected answer.
if [[ "${1:-}" == "--lptx-selftest" ]]; then
  shift
  td="$(mktemp -d "${TMPDIR:-/tmp}/lptx_selftest.XXXXXX")"
  trap 'rm -f "$td/cuobjdump" "$td/o" "$td/e" "$td/m"; rmdir "$td"' EXIT
  cat > "$td/cuobjdump" <<'STUB'
#!/usr/bin/env bash
case "$LPTX_STUB" in
  zero_info) echo "cuobjdump info    : No PTX file found to extract from '$2'. You may try with -all option." >&2 ;;
  one) echo "PTX file    1: x.1.sm_61.ptx" ;;
  two_and_info) printf 'PTX file    1: a.1.sm_61.ptx\nPTX file    2: b.2.sm_61.ptx\n'; echo "cuobjdump info    : No PTX file found" >&2 ;;
  stdout_not_at_start) echo "cuobjdump info    : No PTX file found to extract from '$2'." ;;
  stderr_ptx_line) echo "PTX file    1: x.1.sm_61.ptx" >&2 ;;
  rc1) echo "cuobjdump fatal   : Could not open input file '$2'" >&2; exit 1 ;;
  rc255_with_ptx) echo "PTX file    1: x.1.sm_61.ptx"; exit 255 ;;
esac
STUB
  chmod +x "$td/cuobjdump"
  all=0
  for pr in zero_info:0 one:1 two_and_info:2 stdout_not_at_start:0 stderr_ptx_line:0 rc1:FAIL rc255_with_ptx:FAIL; do
    name="${pr%%:*}" want="${pr#*:}"
    got="$(PATH="$td:$PATH" LPTX_STUB="$name" lptx_count "/stub/$name" "$td/o" "$td/e" 2> /dev/null)" || got=FAIL
    # the pre-r4 merged form (2>&1 + grep -c 'PTX file') on the same stub, for the record
    old="$(PATH="$td:$PATH" LPTX_STUB="$name" cuobjdump -lptx "/stub/$name" > "$td/m" 2>&1 && grep -c 'PTX file' "$td/m" || true)"
    ok=false; [[ "$got" == "$want" ]] && ok=true || all=1
    printf '{"probe":"s2_stub_%s","expect":"%s","got":"%s","merged_pre_r4":"%s","ok":%s}\n' "$name" "$want" "$got" "${old:-FAIL}" "$ok"
  done
  for elf in "$@"; do
    got="$(lptx_count "$elf" "$td/o" "$td/e")" || got=FAIL
    ok=false; [[ "$got" == 0 ]] && ok=true || all=1
    printf '{"probe":"s2_live_%s","expect":"0","got":"%s","stderr":"%s","ok":%s}\n' "$(basename "$elf")" "$got" \
      "$(head -c 200 "$td/e" | tr -d '"\\' | tr '\n' ' ')" "$ok"
  done
  exit "$all"
fi

OUT_JSON="$SWG_DATA/m2-inverse-fullphys/gate.json"
WORK="$SWG_DATA/m2-inverse-fullphys/gate_work"
CACHE=""
ALLOW_DIRTY=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --out) OUT_JSON="$2"; shift 2 ;;
    --work) WORK="$2"; shift 2 ;;
    --oracle-cache) CACHE="$2"; shift 2 ;;
    --allow-dirty) ALLOW_DIRTY=1; shift ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done
# scratch must live inside the lane's data directory (the final cleanup refuses anything else)
LANE_DATA="$(realpath -m "$SWG_DATA/m2-inverse-fullphys")"
case "$(realpath -m "$WORK")/" in "$LANE_DATA"/?*) ;; *) echo "--work must be inside $LANE_DATA" >&2; exit 2 ;; esac
mkdir -p "$(dirname "$OUT_JSON")" "$WORK/res"
RES="$WORK/res"
NJ="$(echo "$SWG_CPUS" | awk -F, '{print NF}')"
RUN=(nice -n 19 taskset -c "$SWG_CPUS")
RUN1=(nice -n 19 taskset -c "${SWG_CPUS_TIMING%%,*}")
GPU=("$ROOT/scripts/gpu_run.sh" --label m2-inverse-fullphys --timeout 3000 --)
PY="$ROOT/tests/batch/gate_m2fp.py"
T0=$(date +%s)

COMMIT="$(git -C "$ROOT" rev-parse HEAD)"
DIRTY="$(git -C "$ROOT" status --porcelain --untracked-files=normal | grep -cv '^?? external$' || true)"
echo "=== [m2-inverse-fullphys gate] commit=$COMMIT dirty=$DIRTY cpus=$SWG_CPUS arch=$SWG_CUDA_ARCH work=$WORK ==="
if [[ "$DIRTY" != 0 && "$ALLOW_DIRTY" != 1 ]]; then
  git -C "$ROOT" status --porcelain >&2
  echo "gate must run on a clean checkout (or --allow-dirty for a dev run; recorded in gate.json)" >&2; exit 1
fi
if [[ -e "$WORK/commit" && "$(cat "$WORK/commit")" != "$COMMIT" ]]; then
  echo "$WORK belongs to commit $(cat "$WORK/commit"): remove it or use --work" >&2; exit 1
fi
echo "$COMMIT" > "$WORK/commit"
printf '{"commit":"%s","dirty_files":%s}\n' "$COMMIT" "$DIRTY" > "$RES/checkout.json"

# ---- S0 oracle -------------------------------------------------------------------------------------------------
if [[ ! -e "$ROOT/external" ]]; then
  if [[ -d "$SWG_ROOT_MAIN/external" ]]; then ln -s "$SWG_ROOT_MAIN/external" "$ROOT/external"; else "$ROOT/scripts/fetch_swan.sh"; fi
fi
PIN="$(awk '/^exe_sha256: /{print $2}' "$ROOT/cmake/oracle_pin.txt")"
[[ -x "$ROOT/oracle/build/serial/swan.exe" ]] || "${RUN[@]}" "$ROOT/scripts/build_oracle.sh" serial > "$RES/oracle_serial.log" 2>&1
got="$(sha256sum "$ROOT/oracle/build/serial/swan.exe" | awk '{print $1}')"
[[ "$got" == "$PIN" ]] || { echo "serial oracle sha256 $got != pin $PIN" >&2; exit 1; }
echo "[S0] oracle serial $PIN"

# ---- S1 builds -------------------------------------------------------------------------------------------------
build() {  # build <preset> <host ON|OFF> <targets...>
  local p="$1" h="$2"; shift 2
  cmake --preset "$p" -DSWG_BUILD_HOST="$h" > "$RES/build_$p.log" 2>&1
  "${RUN[@]}" cmake --build "$ROOT/build/$p" -j "$NJ" --target "$@" >> "$RES/build_$p.log" 2>&1 ||
    { tail -40 "$RES/build_$p.log" >&2; echo "build $p failed" >&2; exit 1; }
}
build cpu ON swangpu batch_fp_tool batch_fp_tool_val batch_unit swg_batch
build cpu-asan OFF batch_fp_tool batch_unit
build cuda OFF batch_fp_tool batch_fp_tool_val batch_unit swg_batch
CPU="$ROOT/build/cpu"; ASAN="$ROOT/build/cpu-asan"; CUDA="$ROOT/build/cuda"
echo "[S1] builds cpu + cpu-asan + cuda OK"

# ---- S2 static -------------------------------------------------------------------------------------------------
{
  fp_syms_rel="$(nm -C "$CUDA/libswg_batch.so" | grep -c 'FullPhysEngine\|fp_mutants_compiled\|fp_stage_device_botlev' || true)"
  fp_syms_tool="$(nm -C "$CUDA/batch_fp_tool" | grep -c 'FullPhysEngine::update_bathymetry' || true)"
  ptx="$(lptx_count "$CUDA/batch_fp_tool" "$RES/lptx_fp_tool.txt" "$RES/lptx_fp_tool.err")" ||
    { cat "$RES/lptx_fp_tool.err" >&2; echo "[S2] cuobjdump -lptx batch_fp_tool failed" >&2; exit 1; }
  ptx_lib="$(lptx_count "$CUDA/libswg_batch.so" "$RES/lptx_libswg_batch.txt" "$RES/lptx_libswg_batch.err")" ||
    { cat "$RES/lptx_libswg_batch.err" >&2; echo "[S2] cuobjdump -lptx libswg_batch.so failed" >&2; exit 1; }
  cuobjdump -res-usage "$CUDA/batch_fp_tool" > "$RES/res_usage_fp_tool.txt" 2>&1 ||
    { tail -20 "$RES/res_usage_fp_tool.txt" >&2; echo "[S2] cuobjdump -res-usage failed" >&2; exit 1; }
  nfn="$(grep -c 'Function ' "$RES/res_usage_fp_tool.txt" || true)"
  badres="$(grep -A1 'Function ' "$RES/res_usage_fp_tool.txt" | grep -o 'STACK:[0-9]* SHARED:[0-9]* LOCAL:[0-9]*' |
            grep -vc 'STACK:0 SHARED:[0-9]* LOCAL:0' || true)"
  exports="$(nm -D --defined-only "$CUDA/libswg_batch.so" | awk '$2=="T"{print $3}' | grep -c '^swg_' || true)"
  printf '{"libswg_batch_fullphys_symbols":%s,"tool_fullphys_symbols":%s,"tool_ptx_files":%s,"tool_device_functions":%s,"tool_stack_or_local_nonzero":%s,"libswg_batch_exports":%s}\n' \
    "$fp_syms_rel" "$fp_syms_tool" "$ptx" "$nfn" "$badres" "$exports" > "$RES/static.json"
}
[[ "$ptx" =~ ^[0-9]+$ && "$ptx_lib" =~ ^[0-9]+$ ]] || { echo "[S2] PTX count not an integer: '$ptx' / '$ptx_lib'" >&2; exit 1; }
[[ "$fp_syms_rel" == 0 && "$fp_syms_tool" -gt 0 && "$ptx" == 0 && "$ptx_lib" == 0 && "$badres" == 0 && "$nfn" -gt 0 ]] ||
  { cat "$RES/static.json" >&2; echo "S2 static failed (libswg_batch.so PTX files: $ptx_lib)" >&2; exit 1; }
echo "[S2] static: $(cat "$RES/static.json")"

# ---- S5 oracle prep (before S4: S4 needs the FIX capsules) ---------------------------------------------------------
if [[ -n "$CACHE" ]]; then export SWG_M2FP_ORACLE_CACHE="$CACHE"; fi
"${RUN[@]}" python3 "$PY" prep "$WORK" "$CPU/host/swangpu" --jobs "$NJ" > "$RES/prep.log" 2>&1 ||
  { tail -20 "$RES/prep.log" >&2; echo "S5 prep failed" >&2; exit 1; }
echo "[S5] oracle + capsules: $(tail -1 "$RES/prep.log")"
python3 "$PY" plans "$WORK" > "$RES/plans.txt"

# ---- S3 coastal regression (lane m2-inverse-engine units + U6b) on the coastal control capsule ----------------------
NOASLR=(setarch "$(uname -m)" -R)   # ASan under Linux 7 high-entropy ASLR (FINDINGS E22)
COASTAL="$WORK/cap/fix_coastal.0001.swgc"
ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 "${NOASLR[@]}" "${RUN[@]}" "$ASAN/batch_unit" --cpu-only \
  --capsule "$COASTAL" --json "$RES/unit_asan.json" > "$RES/batch_unit_asan.log" 2>&1 ||
  { tail -20 "$RES/batch_unit_asan.log" >&2; echo "S3 batch_unit cpu-asan failed" >&2; exit 1; }
"${GPU[@]}" "${RUN1[@]}" "$CUDA/batch_unit" --capsule "$COASTAL" --json "$RES/unit_cuda.json" > "$RES/batch_unit_cuda.log" 2>&1 ||
  { tail -20 "$RES/batch_unit_cuda.log" >&2; echo "S3 batch_unit cuda failed" >&2; exit 1; }
# the summary line of batch_unit itself (the GPU lock wrapper may print after it)
unit_summary() { grep -E '^\[batch_unit\] [0-9]+ passed, [0-9]+ failed$' "$1" | tail -1; }
for k in asan cuda; do
  sline="$(unit_summary "$RES/batch_unit_$k.log")"
  [[ "$sline" =~ \ 0\ failed$ && -n "$sline" ]] || { echo "S3 batch_unit $k: no clean summary line" >&2; exit 1; }
  echo "$sline" > "$RES/batch_unit_$k.summary"
done
echo "[S3] coastal batch_unit cpu-asan: $(cat "$RES/batch_unit_asan.summary") | cuda: $(cat "$RES/batch_unit_cuda.summary")"

# ---- S4 ASan + UBSan on the full-physics engine (plan `asan` of gate_m2fp.py) -------------------------------------
IFS=, read -r -a CPUSET <<< "$SWG_CPUS"
CPU_A="${CPUSET[1]:-${CPUSET[0]}}"; CPU_C="${CPUSET[2]:-${CPUSET[0]}}"
rm -f "$RES/asan_fp.jsonl" "$RES/asan_fp.err" "$RES/asan_fp.rc" "$RES/asan_fp.json"
# S4 runs in the background on its own CPU while S6-S8 run
( ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=print_stacktrace=1 "${NOASLR[@]}" nice -n 19 taskset -c "$CPU_A" "$ASAN/batch_fp_tool" \
    "$WORK/plans/asan.plan" > "$RES/asan_fp.jsonl" 2> "$RES/asan_fp.err"
  echo $? > "$RES/asan_fp.rc" ) &
ASAN_PID=$!

# ---- S6/S7/S8 engine runs ----------------------------------------------------------------------------------------
runone() {  # runone <run> <tool> <backend> <cpu>
  local run="$1" tool="$2" be="$3" cpu="$4" exe
  exe="$([[ "$be" == cuda ]] && echo "$CUDA" || echo "$CPU")/$([[ "$tool" == val ]] && echo batch_fp_tool_val || echo batch_fp_tool)"
  rm -f "$RES/tool_$run.jsonl" "$RES/tool_$run.rc" "$RES/check_$run.json"
  local rc=0
  if [[ "$be" == cuda ]]; then
    "${GPU[@]}" nice -n 19 taskset -c "$cpu" "$exe" "$WORK/plans/$run.plan" > "$RES/tool_$run.jsonl" 2> "$RES/tool_$run.err" || rc=$?
  else
    nice -n 19 taskset -c "$cpu" "$exe" "$WORK/plans/$run.plan" > "$RES/tool_$run.jsonl" 2> "$RES/tool_$run.err" || rc=$?
  fi
  echo "$rc" > "$RES/tool_$run.rc"
  python3 "$PY" check "$WORK" "$run"
}
runs_of() {  # runs_of cpu|cuda
  python3 -c "import json; d=json.load(open('$WORK/plans/index.json')); print(' '.join(k for k, v in d.items() if v['backend'] == '$1'))"
}
( for run in $(runs_of cpu); do runone "$run" "$(python3 -c "import json; print(json.load(open('$WORK/plans/index.json'))['$run']['tool'])")" cpu "$CPU_C"; done ) \
  > "$RES/runs_cpu.log" 2>&1 &
CPU_PID=$!
for run in $(runs_of cuda); do
  runone "$run" "$(python3 -c "import json; print(json.load(open('$WORK/plans/index.json'))['$run']['tool'])")" cuda "${SWG_CPUS_TIMING%%,*}"
done 2>&1 | tee "$RES/runs_cuda.log"
wait "$CPU_PID" || true
cat "$RES/runs_cpu.log"
wait "$ASAN_PID" || true
python3 "$PY" asan "$WORK" || { tail -30 "$RES/asan_fp.err" >&2; echo "S4 ASan run failed" >&2; exit 1; }
echo "[S4] ASan + UBSan batch_fp_tool clean ($(wc -l < "$RES/asan_fp.jsonl") records)"

# ---- S9 score ----------------------------------------------------------------------------------------------------
# no stale verdict can survive a crashed scorer / selftest (resume of the same work dir, or a killed earlier run): every
# file the final verdict reads is deleted first, and the scorer's own exit code is part of the verdict
rm -f "$OUT_JSON" "$OUT_JSON.tmp" "$RES/scorer_selftest.json"
python3 "$PY" selftest "$WORK" "$RES/scorer_selftest.json" || true
rc=0
python3 "$PY" score "$WORK" "$OUT_JSON.tmp" || rc=$?
python3 - "$OUT_JSON.tmp" "$OUT_JSON" "$COMMIT" "$DIRTY" "$RES" "$(( $(date +%s) - T0 ))" "$ROOT/tests/batch" "$rc" <<'EOF'
import json, sys, os
src, dst, commit, dirty, res, wall, tb, score_rc = sys.argv[1:9]
sys.path.insert(0, tb)
from gate_m2 import load_strict
from gate_m2fp import s9_fails
g = load_strict(src)
st = load_strict(os.path.join(res, "static.json"))
sel = load_strict(os.path.join(res, "scorer_selftest.json")) if os.path.exists(os.path.join(res, "scorer_selftest.json")) else None
asan = load_strict(os.path.join(res, "asan_fp.json")) if os.path.exists(os.path.join(res, "asan_fp.json")) else None
units = {k: open(os.path.join(res, "batch_unit_%s.summary" % k)).read().strip() for k in ("asan", "cuda")}
g.update(commit=commit, dirty=dirty != "0", dirty_files=int(dirty), static=st, scorer_selftest=sel, asan_fullphys=asan,
         coastal_batch_unit=units, wall_s=int(wall))
g["fails"].extend(s9_fails(sel, asan, dirty, score_rc, g.get("pass")))
g["score_rc"] = int(score_rc)
g["pass"] = not g["fails"]
tmp = dst + ".tmp2"
json.dump(g, open(tmp, "w"), indent=1, sort_keys=True, allow_nan=False)
os.replace(tmp, dst)
print("[gate] pass=%s fails=%s" % (g["pass"], g["fails"]))
EOF
rm -f "$OUT_JSON.tmp"
# generate -> check -> delete: oracle hotfiles / .mat, capsules and dumps are not kept (no variable-path rm -rf: a
# validated helper removes exactly these scratch directories inside $SWG_DATA/m2-inverse-fullphys, never via a symlink)
python3 "$PY" clean "$WORK"
"$ROOT/scripts/agent/disk_check.sh" > "$RES/disk_check.log" 2>&1 || true
python3 -c "import json,sys; g=json.load(open('$OUT_JSON')); sys.exit(0 if g['pass'] is True else 1)"
