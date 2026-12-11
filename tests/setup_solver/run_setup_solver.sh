#!/usr/bin/env bash
# Gate of lane/stage2-setup-surfbeat (M-S2E): SETUPP/SETUP2D, SwanIEM surfbeat, obstacle/diffraction D-M4-SCOPE pieces.
#   1. verbatim reference: swan_ref_driver.f90 linked against the pinned pristine oracle objects (swan.exe sha256
#      bbd80445...; swanmain.o copied to scratch and main renamed with objcopy) -> named input/output records
#   2. branch witness: the same driver linked against a private --coverage twin (records must be byte identical);
#      gcov line witnesses of every targeted regime (tests/setup_solver/witness_routines.json)
#   3. strict CPU (-Werror, -ffp-contract=off) + ASan/UBSan: 0 bit diffs on every record
#   4. strict CUDA sm_$SWG_CUDA_ARCH (--fmad=false, -Werror, 0 spills, 0 local memory) on the GPU via gpu_run.sh:
#      0 bit diffs (device executors and serial executors) + offline sm_120 compile with the same ptxas checks
#   5. compute-sanitizer memcheck + racecheck: 0 errors / 0 hazards
#   6. live mutants on scratch copies of src/phys/setup_solver: every one KILLED (comparator ran, rc 1, diffs > 0)
#   7. frozen pinned-serial decks tests/cases/m5_setup_*: output SHA-256 equal to case.json (--adopt-fixtures freezes)
#   8. gate.json
# Usage: bash tests/setup_solver/run_setup_solver.sh [--adopt-fixtures] [--skip-oracle] [--only <step,...>]
set -euo pipefail
export LC_ALL=C

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
export SWG_CPUS="${SWG_CPUS:-5,11}" SWG_CPUS_TIMING="${SWG_CPUS_TIMING:-5}"
source "$ROOT/scripts/host.sh"

ADOPT=0
SKIP_ORACLE=0
ONLY=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --adopt-fixtures) ADOPT=1 ;;
    --skip-oracle) SKIP_ORACLE=1 ;;
    --only) ONLY="$2"; shift ;;
    *) echo "[setup_solver] unknown arg: $1" >&2; exit 2 ;;
  esac
  shift
done
want() { [[ -z "$ONLY" || ",$ONLY," == *",$1,"* ]]; }

LANE="stage2-setup-surfbeat"
LANE_DIR="$SWG_DATA/$LANE"
SCRATCH="$LANE_DIR/gate_tmp"
LOG_DIR="$LANE_DIR/logs"
COV_DIR="$LANE_DIR/cov"
mkdir -p "$SCRATCH" "$LOG_DIR"
GATE_JSON="$LANE_DIR/gate.json"
rm -f "$GATE_JSON"

PY="${SWG_PY:-python3}"
RUN=(nice -n 19 taskset -c "$SWG_CPUS")
T="$ROOT/tests/setup_solver"
TEST_SRC="$T/test_setup_solver.cpp"
declare -A RESULT

# ---- pinned oracle objects
ORACLE_DIR="$SWG_ROOT_MAIN/oracle/build/serial"
EXPECTED_SHA="bbd80445984023a905c26d6f2c684ad087bd3afe2ff33cab4f0aeef397c7302f"
ACTUAL_SHA="$(sha256sum "$ORACLE_DIR/swan.exe" | awk '{print $1}')"
if [[ "$ACTUAL_SHA" != "$EXPECTED_SHA" ]]; then
  echo "[FAIL] oracle sha256 mismatch: $ACTUAL_SHA" >&2
  exit 1
fi

link_driver() {  # <object dir> <output exe> [extra flags...]
  local od="$1" out="$2"; shift 2
  local sm="$SCRATCH/$(basename "$out")_swanmain.o"
  cp "$od/swanmain.o" "$sm"
  objcopy --redefine-sym main=swan_orig_main --redefine-sym MAIN__=swan_orig_MAIN__ "$sm"
  local objs=("$sm") o b
  for o in "$od"/*.o; do
    b="$(basename "$o")"
    [[ "$b" == swanmain.o || "$b" == swanhcat.o ]] && continue
    objs+=("$o")
  done
  (cd "$SCRATCH" && "${RUN[@]}" gfortran -O -fno-second-underscore -fallow-argument-mismatch \
     -Wall -Wextra -Wno-compare-reals -Werror "$@" "-I$od" "$T/swan_ref_driver.f90" "${objs[@]}" -o "$out" -lm)
  rm -f "$sm"
}

REF="$SCRATCH/ref.rec"
EXPECTED_REF_SHA="bdb5fa6e6eb2ebe6a73ef2612f77806b70f819f133436c9ac26864c7b1b22e21"
echo "=== [1] verbatim pristine SWAN 41.51 objects -> reference records ==="
link_driver "$ORACLE_DIR" "$SCRATCH/swan_ref_driver"
MALLOC_PERTURB_=42 timeout 300 "${RUN[@]}" "$SCRATCH/swan_ref_driver" "$REF" | tee "$LOG_DIR/ref_driver.log"
MALLOC_PERTURB_=173 timeout 300 "${RUN[@]}" "$SCRATCH/swan_ref_driver" "$SCRATCH/ref2.rec" >/dev/null
cmp "$REF" "$SCRATCH/ref2.rec"
rm -f "$SCRATCH/ref2.rec"
ACTUAL_REF_SHA="$(sha256sum "$REF" | awk '{print $1}')"
if [[ "$ACTUAL_REF_SHA" != "$EXPECTED_REF_SHA" ]]; then
  echo "[FAIL] pristine reference stream SHA-256 mismatch: got $ACTUAL_REF_SHA expected $EXPECTED_REF_SHA" >&2
  exit 1
fi
RESULT[ref_records_deterministic]=PASS
sha256sum "$REF" | tee "$LOG_DIR/ref_records.sha256"

if want cov; then
  echo "=== [2] coverage twin: identical records + gcov branch witnesses ==="
  if [[ ! -f "$COV_DIR/swancom1.o" ]]; then
    echo "[FAIL] coverage twin missing at $COV_DIR (build: make ser FLAGS_OPT='-O --coverage' in a copy)" >&2
    exit 1
  fi
  find "$COV_DIR" -maxdepth 1 -name '*.gcda' -delete
  rm -f "$SCRATCH"/swan_ref_cov*.gcda "$SCRATCH"/swan_ref_cov*.gcno
  link_driver "$COV_DIR" "$SCRATCH/swan_ref_cov" --coverage
  timeout 600 "${RUN[@]}" "$SCRATCH/swan_ref_cov" "$SCRATCH/ref_cov.rec" >/dev/null
  cmp "$REF" "$SCRATCH/ref_cov.rec"
  rm -f "$SCRATCH/ref_cov.rec" "$SCRATCH/swan_ref_cov"
  "$PY" "$T/routine_witness.py" "$COV_DIR" "$T/witness_routines.json" "$LOG_DIR/routine_witness.json" \
    | tee "$LOG_DIR/routine_witness.log"
  RESULT[routine_branch_witness]=PASS
fi

# Build 6 adversarial scratch negative fixtures from $REF (never edits $REF):
#   1. out_omit:     delete all 27 sb_unif.* records while keeping END
#   2. out_trunc:    strip the final END record (60 bytes)
#   3. out_relabel:  replace all 16 su_lsetup2.* records with su_small.* renamed to su_lsetup2.* (keeps END)
#   4. out_short:    shorten su_small.iconst from 8 int32 words to 7 int32 words with adjusted header n=7 (keeps END)
#   5. out_zero_fm:  zero all 28 FMARKER==1 entries in ob_unstr.fmarker (all 158 ints -> 0, keeps END)
#   6. out_sb_etrsh: modify sb_unif e_trsh 0.05->0.08 and shrink sb_unif.out.{iwt,itt,iss} lengths (keeps END)
make_negative_recs() {
  local src="$1" out_omit="$2" out_trunc="$3" out_relabel="$4" out_short="$5" out_zero_fm="$6" out_sb_etrsh="$7"
  "$PY" - "$src" "$out_omit" "$out_trunc" "$out_relabel" "$out_short" "$out_zero_fm" "$out_sb_etrsh" <<'PY'
import struct, sys
src, out_omit, out_trunc, out_relabel, out_short, out_zero_fm, out_sb_etrsh = sys.argv[1:8]
data = open(src, "rb").read()
pos, recs = 0, []
while pos + 56 <= len(data):
    nm = data[pos:pos + 48]
    kind, n = struct.unpack("<ii", data[pos + 48:pos + 56])
    end = pos + 56 + 4 * n
    name = nm.decode("ascii").rstrip(" ")
    recs.append((name, kind, n, data[pos + 56:end], data[pos:end]))
    pos = end
    if name == "END":
        break

def pack_rec(name, kind, n, payload):
    return name.ljust(48).encode("ascii") + struct.pack("<ii", kind, n) + payload

# 1. Omit sb_unif.*
omit_buf, dropped = bytearray(), 0
for name, _k, _n, _p, raw in recs:
    if name.startswith("sb_unif."):
        dropped += 1
        continue
    omit_buf.extend(raw)
if dropped != 27:
    sys.exit(f"[neg_rec] expected 27 sb_unif.* records to drop, got {dropped}")
open(out_omit, "wb").write(omit_buf)

# 2. Truncated stream (missing END)
open(out_trunc, "wb").write(data[:-60])

# 3. Relabel su_small.* as su_lsetup2.*
su_small_recs = [(name[len("su_small."):], kind, n, payload) for name, kind, n, payload, _ in recs if name.startswith("su_small.")]
if len(su_small_recs) != 16:
    sys.exit(f"[neg_rec] expected 16 su_small.* records, got {len(su_small_recs)}")
relabel_buf, inserted = bytearray(), False
for name, _k, _n, _p, raw in recs:
    if name.startswith("su_lsetup2."):
        if not inserted:
            for field, k2, n2, p2 in su_small_recs:
                relabel_buf.extend(pack_rec("su_lsetup2." + field, k2, n2, p2))
            inserted = True
        continue
    relabel_buf.extend(raw)
if not inserted:
    sys.exit("[neg_rec] expected su_lsetup2.* records to replace")
open(out_relabel, "wb").write(relabel_buf)

# 4. Shorten su_small.iconst from 8 words to 7 words
short_buf, shortened = bytearray(), False
for name, kind, n, payload, raw in recs:
    if name == "su_small.iconst":
        if kind != 2 or n != 8:
            sys.exit(f"[neg_rec] expected su_small.iconst int32[8], got kind={kind} n={n}")
        short_buf.extend(pack_rec(name, kind, 7, payload[:28]))
        shortened = True
    else:
        short_buf.extend(raw)
if not shortened:
    sys.exit("[neg_rec] expected su_small.iconst record")
open(out_short, "wb").write(short_buf)

# 5. Zero all 28 FMARKER==1 entries in ob_unstr.fmarker
fm_buf, zeroed = bytearray(), False
for name, kind, n, payload, raw in recs:
    if name == "ob_unstr.fmarker":
        vals = struct.unpack("<" + "i" * n, payload)
        if sum(1 for v in vals if v == 1) != 28:
            sys.exit("[neg_rec] expected 28 FMARKER==1 entries in ob_unstr.fmarker")
        fm_buf.extend(pack_rec(name, kind, n, b"\x00" * (4 * n)))
        zeroed = True
    else:
        fm_buf.extend(raw)
if not zeroed:
    sys.exit("[neg_rec] expected ob_unstr.fmarker record")
open(out_zero_fm, "wb").write(fm_buf)

# 6. Modify sb_unif e_trsh 0.05->0.08 and shrink sb_unif.out.{nif,nff,iwt,itt,iss}
sb_buf, modded = bytearray(), 0
for name, kind, n, payload, raw in recs:
    if name == "sb_unif.cpar":
        vals = list(struct.unpack("<" + "f" * n, payload))
        vals[10] = 0.08
        sb_buf.extend(pack_rec(name, kind, n, struct.pack("<" + "f" * n, *vals)))
        modded += 1
    elif name == "sb_unif.out.nif":
        sb_buf.extend(pack_rec(name, kind, 1, struct.pack("<i", 20)))
        modded += 1
    elif name == "sb_unif.out.nff":
        sb_buf.extend(pack_rec(name, kind, 1, struct.pack("<i", 6)))
        modded += 1
    elif name in ("sb_unif.out.iwt", "sb_unif.out.itt"):
        sb_buf.extend(pack_rec(name, kind, 20, payload[:80]))
        modded += 1
    elif name == "sb_unif.out.iss":
        sb_buf.extend(pack_rec(name, kind, 6, payload[:24]))
        modded += 1
    else:
        sb_buf.extend(raw)
if modded != 6:
    sys.exit(f"[neg_rec] expected 6 sb_unif records modified, got {modded}")
open(out_sb_etrsh, "wb").write(sb_buf)
PY
}

check_full_summary() {  # <log> <label>
  if ! grep -q "cases 53/53 (52 verbatim + 1 swompu), words compared [1-9][0-9]*, failures 0$" "$1"; then
    echo "[FAIL] $2: missing full 53/53 0-failure summary in $1" >&2
    tail -10 "$1" >&2
    exit 1
  fi
}

check_neg_rejected() {  # <label> <rc> <log> <pattern>
  local lbl="$1" rc="$2" log="$3" pat="$4"
  if [[ "$rc" -ne 1 ]] || ! grep -q "$pat" "$log"; then
    echo "[FAIL] negative $lbl accepted or wrong diagnostic (rc=$rc, want rc=1 and '$pat')" >&2
    tail -20 "$log" >&2
    exit 1
  fi
}

# Single-read TOCTOU proof: feed $REF once into a named pipe (FIFO). A binary that reopens --ref
# after hashing would block/timeout on the second open; single-read verify+parse passes 53/53.
check_single_read_fifo() {  # <label> <log> <cmd...>
  local lbl="$1" log="$2"; shift 2
  local fifo="$SCRATCH/ref_once_${lbl}.fifo"
  rm -f "$fifo"
  mkfifo "$fifo"
  (timeout 1200 cat "$REF" > "$fifo") &
  local wpid=$!
  local rc=0
  "$@" --ref "$fifo" > "$log" 2>&1 || rc=$?
  if [[ "$rc" -ne 0 ]]; then
    kill "$wpid" 2>/dev/null || true
    wait "$wpid" 2>/dev/null || true
    rm -f "$fifo"
    echo "[FAIL] single-read FIFO proof $lbl failed (rc=$rc)" >&2
    tail -20 "$log" >&2
    exit 1
  fi
  wait "$wpid"
  rm -f "$fifo"
  check_full_summary "$log" "single_read_${lbl}"
}

CXX_STRICT=(-std=c++17 -O2 "-I$ROOT/src" "-I$T" -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion
            -Werror -ffp-contract=off -fno-fast-math)
OMIT_REF="$SCRATCH/ref_omit_sb_unif.rec"
TRUNC_REF="$SCRATCH/ref_trunc.rec"
RELABEL_REF="$SCRATCH/ref_relabel_lsetup2.rec"
SHORT_IC_REF="$SCRATCH/ref_short_iconst.rec"
ZERO_FM_REF="$SCRATCH/ref_zero_fmarker.rec"
SB_ETRSH_REF="$SCRATCH/ref_sb_etrsh.rec"
make_negative_recs "$REF" "$OMIT_REF" "$TRUNC_REF" "$RELABEL_REF" "$SHORT_IC_REF" "$ZERO_FM_REF" "$SB_ETRSH_REF"
SHA_PAT="reference stream SHA-256 mismatch: expected $EXPECTED_REF_SHA"

if want cpu; then
  echo "=== [3] strict CPU + ASan/UBSan + 6 adversarial stream-pinning negatives ==="
  "${RUN[@]}" g++ "${CXX_STRICT[@]}" "$TEST_SRC" -o "$SCRATCH/t_cpu" -lm
  "${RUN[@]}" g++ "${CXX_STRICT[@]/-O2/-O1}" -g -fsanitize=address,undefined -fno-sanitize-recover=all \
    -fno-omit-frame-pointer "$TEST_SRC" -o "$SCRATCH/t_asan" -lm
  timeout 600 "${RUN[@]}" "$SCRATCH/t_cpu" --ref "$REF" | tee "$LOG_DIR/cpu.log"
  check_full_summary "$LOG_DIR/cpu.log" "cpu"
  timeout 900 "${RUN[@]}" "$SCRATCH/t_asan" --ref "$REF" > "$LOG_DIR/asan.log" 2>&1 || { tail -30 "$LOG_DIR/asan.log"; exit 1; }
  check_full_summary "$LOG_DIR/asan.log" "asan"
  tail -1 "$LOG_DIR/asan.log"
  check_single_read_fifo cpu "$LOG_DIR/single_read_cpu.log" timeout 120 "${RUN[@]}" "$SCRATCH/t_cpu"
  echo "[PASS] cpu single-read FIFO proof (53/53 from one-shot pipe, 0 second open)"
  for pair in "omit_sb_unif:$OMIT_REF" "trunc_end:$TRUNC_REF" "relabel_lsetup2:$RELABEL_REF" \
              "short_iconst:$SHORT_IC_REF" "zero_fmarker:$ZERO_FM_REF" "sb_etrsh:$SB_ETRSH_REF"; do
    lbl="${pair%%:*}"
    rpath="${pair#*:}"
    rc_n=0
    timeout 120 "${RUN[@]}" "$SCRATCH/t_cpu" --ref "$rpath" > "$LOG_DIR/neg_${lbl}_cpu.log" 2>&1 || rc_n=$?
    check_neg_rejected "cpu_${lbl}" "$rc_n" "$LOG_DIR/neg_${lbl}_cpu.log" "$SHA_PAT"
  done
  echo "[PASS] cpu negatives (6/6 RED rc=1 via SHA-256 pin): omit, trunc, relabel, short_iconst, zero_fmarker, sb_etrsh"
  RESULT[cpu_strict_0bit]=PASS
  RESULT[cpu_asan_ubsan]=PASS
  RESULT[schema_negatives_cpu]=PASS
fi

NVCC_STRICT=(-std=c++17 -O2 "-I$ROOT/src" "-I$T" --fmad=false -Wno-deprecated-gpu-targets -Werror all-warnings
             "-Xcompiler=-Wall,-Wextra,-Werror,-ffp-contract=off"
             -Xptxas=-v,-warn-spills,-warn-lmem-usage,-Werror)
[[ -n "${CUDAHOSTCXX:-}" ]] && NVCC_STRICT=(-ccbin "$CUDAHOSTCXX" "${NVCC_STRICT[@]}")
check_ptxas() {  # <log> <label>
  local bad
  bad="$(grep -E "bytes stack frame" "$1" | grep -v "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads" || true)"
  if [[ -n "$bad" ]]; then echo "[FAIL] $2: stack frame / spills:" >&2; echo "$bad" >&2; exit 1; fi
  echo "[PASS] $2: 0 bytes stack frame, 0 spills on every kernel ($(grep -c 'Compiling entry' "$1") entries)"
}
if want cuda; then
  echo "=== [4] strict CUDA sm_${SWG_CUDA_ARCH} + offline sm_120 + 6 adversarial stream-pinning negatives ==="
  "${RUN[@]}" nvcc "${NVCC_STRICT[@]}" -gencode "arch=compute_${SWG_CUDA_ARCH},code=sm_${SWG_CUDA_ARCH}" \
    -x cu "$TEST_SRC" -o "$SCRATCH/t_cuda" > "$LOG_DIR/ptxas_sm${SWG_CUDA_ARCH}.log" 2>&1 \
    || { cat "$LOG_DIR/ptxas_sm${SWG_CUDA_ARCH}.log"; exit 1; }
  "${RUN[@]}" nvcc "${NVCC_STRICT[@]}" -gencode "arch=compute_120,code=sm_120" \
    -x cu -c "$TEST_SRC" -o "$SCRATCH/t_sm120.o" > "$LOG_DIR/ptxas_sm120.log" 2>&1 \
    || { cat "$LOG_DIR/ptxas_sm120.log"; exit 1; }
  rm -f "$SCRATCH/t_sm120.o"
  check_ptxas "$LOG_DIR/ptxas_sm${SWG_CUDA_ARCH}.log" "sm_${SWG_CUDA_ARCH}"
  check_ptxas "$LOG_DIR/ptxas_sm120.log" "sm_120"
  "$ROOT/scripts/gpu_run.sh" --label "$LANE" --timeout 600 -- "$SCRATCH/t_cuda" --ref "$REF" | tee "$LOG_DIR/cuda.log"
  check_full_summary "$LOG_DIR/cuda.log" "cuda"
  check_single_read_fifo cuda "$LOG_DIR/single_read_cuda.log" "$ROOT/scripts/gpu_run.sh" --label "$LANE" --timeout 300 -- "$SCRATCH/t_cuda"
  echo "[PASS] cuda single-read FIFO proof (53/53 from one-shot pipe, 0 second open)"
  for pair in "omit_sb_unif:$OMIT_REF" "trunc_end:$TRUNC_REF" "relabel_lsetup2:$RELABEL_REF" \
              "short_iconst:$SHORT_IC_REF" "zero_fmarker:$ZERO_FM_REF" "sb_etrsh:$SB_ETRSH_REF"; do
    lbl="${pair%%:*}"
    rpath="${pair#*:}"
    rc_n=0
    "$ROOT/scripts/gpu_run.sh" --label "$LANE" --timeout 300 -- "$SCRATCH/t_cuda" --ref "$rpath" \
      > "$LOG_DIR/neg_${lbl}_cuda.log" 2>&1 || rc_n=$?
    check_neg_rejected "cuda_${lbl}" "$rc_n" "$LOG_DIR/neg_${lbl}_cuda.log" "$SHA_PAT"
  done
  echo "[PASS] cuda negatives (6/6 RED rc=1 via SHA-256 pin): omit, trunc, relabel, short_iconst, zero_fmarker, sb_etrsh"
  RESULT[cuda_0bit]=PASS
  RESULT[cuda_0spill_0lmem_sm61_sm120]=PASS
  RESULT[schema_negatives_cuda]=PASS
fi

if want sanitize; then
  echo "=== [5] compute-sanitizer memcheck + racecheck ==="
  SAN_ARGS=(--ref "$REF")
  if [[ -n "${SAN_ONLY:-}" ]]; then
    SAN_ARGS+=(--only "$SAN_ONLY")
  fi
  for tool in memcheck racecheck; do
    "$ROOT/scripts/gpu_run.sh" --label "$LANE" --timeout 1800 -- compute-sanitizer --tool "$tool" --error-exitcode 3 \
      "$SCRATCH/t_cuda" "${SAN_ARGS[@]}" > "$LOG_DIR/sanitize_${tool}.log" 2>&1 \
      || { tail -40 "$LOG_DIR/sanitize_${tool}.log"; exit 1; }
    grep -E "ERROR SUMMARY|RACECHECK SUMMARY" "$LOG_DIR/sanitize_${tool}.log" | tail -1
    grep -qE "(ERROR|RACECHECK) SUMMARY: 0 (errors|hazards)" "$LOG_DIR/sanitize_${tool}.log"
    if [[ -z "${SAN_ONLY:-}" ]]; then
      check_full_summary "$LOG_DIR/sanitize_${tool}.log" "sanitize_${tool}"
    fi
  done
  if [[ -n "${SAN_ONLY:-}" ]]; then
    RESULT[sanitizer_memcheck_racecheck]="PARTIAL(SAN_ONLY=${SAN_ONLY})"
  else
    RESULT[sanitizer_memcheck_racecheck]=PASS
  fi
fi

if want mutants; then
  echo "=== [6] live mutants ==="
  bash "$T/mutants.sh" "$ROOT" "$SCRATCH" "$REF" | tee "$LOG_DIR/mutants.log"
  RESULT[live_mutants]="$(grep -o 'KILLED [0-9]*/[0-9]*' "$LOG_DIR/mutants.log" | tail -1)"
fi

if want oracle && [[ "$SKIP_ORACLE" -eq 0 ]]; then
  echo "=== [7] frozen pinned-serial decks + gcov branch witnesses ==="
  WT_LINKED_ORACLE=0
  if [[ ! -e "$ROOT/oracle/build/serial/swan.exe" && "$ROOT" != "$SWG_ROOT_MAIN" ]]; then
    mkdir -p "$ROOT/oracle/build"
    ln -s "$SWG_ROOT_MAIN/oracle/build/serial" "$ROOT/oracle/build/serial"
    [[ -f "$SWG_ROOT_MAIN/oracle/build/serial.fingerprint" ]] && \
      ln -s "$SWG_ROOT_MAIN/oracle/build/serial.fingerprint" "$ROOT/oracle/build/serial.fingerprint"
    WT_LINKED_ORACLE=1
    trap 'if [[ "$WT_LINKED_ORACLE" -eq 1 ]]; then rm -f "$ROOT/oracle/build/serial" "$ROOT/oracle/build/serial.fingerprint"; rmdir "$ROOT/oracle/build" 2>/dev/null || true; fi' EXIT
  fi
  for cdir in "$ROOT"/tests/cases/m5_setup_*; do
    cname="$(basename "$cdir")"
    out="$SCRATCH/oracle_$cname"
    rm -rf "$out"
    "$ROOT/scripts/run_case.sh" "$cname" serial "$out" > "$LOG_DIR/oracle_$cname.log" 2>&1 \
      || { tail -20 "$LOG_DIR/oracle_$cname.log"; exit 1; }
    if [[ "$ADOPT" -eq 1 ]]; then
      "$PY" "$ROOT/oracle/tools/caseman.py" adopt "$cname" "$out"
    else
      "$PY" "$T/check_frozen.py" "$ROOT" "$cname" "$out"
    fi
    rm -rf "$SCRATCH/oracle_$cname"
    if [[ -x "$COV_DIR/swan.exe" ]]; then
      gdir="$SCRATCH/gcov_$cname"
      rm -rf "$gdir"
      "$PY" "$T/gcov_witness.py" "$cname" "$COV_DIR" "$gdir" "$LOG_DIR/gcov_${cname}.json"
      rm -rf "$gdir"
    fi
  done
  if [[ "$WT_LINKED_ORACLE" -eq 1 ]]; then
    rm -f "$ROOT/oracle/build/serial" "$ROOT/oracle/build/serial.fingerprint"
    rmdir "$ROOT/oracle/build" 2>/dev/null || true
    WT_LINKED_ORACLE=0
  fi
  RESULT[frozen_decks]=PASS
fi

{
  for k in "${!RESULT[@]}"; do printf '%s\t%s\n' "$k" "${RESULT[$k]}"; done
} > "$SCRATCH/results.tsv"
"$PY" - "$ROOT" "$GATE_JSON" "$SCRATCH/results.tsv" "$ACTUAL_SHA" "$SWG_CUDA_ARCH" "$ONLY" "${SAN_ONLY:-}" "$SKIP_ORACLE" "$ACTUAL_REF_SHA" <<'PY'
import datetime, pathlib, subprocess, sys
root = pathlib.Path(sys.argv[1])
sys.path.insert(0, str(root / "tests" / "lib"))
import swg_evidence
res = dict(l.rstrip("\n").split("\t", 1) for l in open(sys.argv[3]) if l.strip())
head = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
only_arg, san_only, skip_oracle, ref_sha = sys.argv[6], sys.argv[7], int(sys.argv[8]), sys.argv[9]
required_full = {
    "ref_records_deterministic",
    "routine_branch_witness",
    "cpu_strict_0bit",
    "cpu_asan_ubsan",
    "schema_negatives_cpu",
    "cuda_0bit",
    "cuda_0spill_0lmem_sm61_sm120",
    "schema_negatives_cuda",
    "sanitizer_memcheck_racecheck",
    "live_mutants",
    "frozen_decks",
}
is_partial = bool(only_arg) or bool(san_only) or (skip_oracle != 0) or not required_full.issubset(res.keys())
gate = {
    "lane": "stage2-setup-surfbeat",
    "utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "head": head,
    "oracle_sha256": sys.argv[4],
    "ref_records_sha256": ref_sha,
    "cuda_arch": "sm_" + sys.argv[5],
    "steps": res,
    "partial": is_partial,
    "verdict": "PASS",
}
swg_evidence.atomic_dump_json(gate, sys.argv[2], indent=2)
print(f"[gate] {sys.argv[2]}: {len(res)} steps PASS (partial={gate['partial']})")
PY
rm -f "$SCRATCH"/t_cpu "$SCRATCH"/t_asan "$SCRATCH"/swan_ref_driver "$OMIT_REF" "$TRUNC_REF" "$RELABEL_REF" "$SHORT_IC_REF" "$ZERO_FM_REF" "$SB_ETRSH_REF"
echo "=== stage2-setup-surfbeat gate PASS ==="
