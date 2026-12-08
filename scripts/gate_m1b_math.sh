#!/usr/bin/env bash
# Pre-registered gate for lane m1b-math (design v1.6 §2 NUMERIC, ADR-0002 §4, ADR-0004 §3, ADR-0006 §4 K6).
#
# Usage:
#   scripts/gate_m1b_math.sh [--fast] [--out <gate.json>] [--work <dir>]
#
# Every check has a negative proof that runs in the gate (Astra pass-2 findings 1-5): a mutated pin
# file, capture directory, replay file, checker (`--mutant=`) or result JSON must fail with the exact
# expected diagnostic. Verified negatives are appended to $WORK/negatives.tsv; the scorer
# (tests/math/gate_score.py) requires the complete list and re-proves its own checks on mutated results.
set -euo pipefail
export LC_ALL=C

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/scripts/host.sh"

FAST=0
OUT_JSON="$SWG_DATA/m1b-math/gate.json"
WORK="$SWG_DATA/m1b-math/gate_work"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --fast) FAST=1; shift ;;
    --out) OUT_JSON="$2"; shift 2 ;;
    --work) WORK="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

mkdir -p "$(dirname "$OUT_JSON")" "$WORK"
NEG_TSV="$WORK/negatives.tsv"
: > "$NEG_TSV"
MUTANTS_PY="$ROOT/tests/math/gate_mutants.py"

# verify_negative <name> <want_rc> <ERE that must match one line of the log> <log> <rc>
# A negative counts only if the checker exited with exactly <want_rc> AND printed the expected diagnostic.
verify_negative() {
  local name="$1" want_rc="$2" pat="$3" log="$4" rc="$5"
  if [[ "$rc" != "$want_rc" ]]; then
    echo "Negative $name: expected rc=$want_rc, got rc=$rc!" >&2; tail -n 20 "$log" >&2; return 1
  fi
  if ! grep -qE -- "$pat" "$log"; then
    echo "Negative $name: rc=$rc without expected diagnostic /$pat/!" >&2; tail -n 20 "$log" >&2; return 1
  fi
  printf '%s\trc=%s %s\n' "$name" "$rc" "$(grep -m1 -E -- "$pat" "$log" | cut -c1-200)" >> "$NEG_TSV"
}
# expect_fail <name> <want_rc> <ERE> <log> -- <cmd...>: run a negative now and verify it.
expect_fail() {
  local name="$1" want_rc="$2" pat="$3" log="$4"
  [[ "${5:-}" == "--" ]] || { echo "expect_fail $name: missing -- before the command" >&2; return 1; }
  shift 5
  local rc=0
  "$@" > "$log" 2>&1 || rc=$?
  verify_negative "$name" "$want_rc" "$pat" "$log" "$rc"
}

COMMIT="$(git -C "$ROOT" rev-parse --short=12 HEAD 2>/dev/null || echo nogit)"
DIRTY="$(git -C "$ROOT" status --porcelain --untracked-files=no 2>/dev/null | wc -l)"
NTHREADS="$(echo "$SWG_CPUS" | awk -F, '{print NF}')"
[[ "$NTHREADS" -ge 1 && "$NTHREADS" -le 4 ]] || NTHREADS=2

echo "=== [m1b-math gate] commit=$COMMIT dirty=$DIRTY fast=$FAST cpus=$SWG_CPUS nthreads=$NTHREADS work=$WORK ==="

if [[ ! -e "$ROOT/external" ]]; then
  if [[ -n "${SWG_EXTERNAL:-}" ]]; then
    ln -s "$SWG_EXTERNAL" "$ROOT/external"
  elif [[ -d "$SWG_ROOT_MAIN/external" ]]; then
    ln -s "$SWG_ROOT_MAIN/external" "$ROOT/external"
  else
    "$ROOT/scripts/fetch_swan.sh"
  fi
fi

# --- 1. Attest pinned serial oracle + K6 runtime libm/libgfortran/IFUNC/MXCSR pin ---
PIN_FILE="$ROOT/cmake/oracle_pin.txt"
EXPECTED_SHA="$(awk '/^exe_sha256: /{print $2}' "$PIN_FILE")"
EXPECTED_LIBM_SHA="$(awk '/^libm_sha256: /{print $2}' "$PIN_FILE")"
EXPECTED_LIBGF_SHA="$(awk '/^libgfortran_sha256: /{print $2}' "$PIN_FILE")"
EXE=""
for cand in "$ROOT/oracle/build/serial/swan.exe" "$SWG_ROOT_MAIN/oracle/build/serial/swan.exe"; do
  if [[ -x "$cand" ]]; then
    GOT_SHA="$(sha256sum "$cand" | awk '{print $1}')"
    if [[ "$GOT_SHA" == "$EXPECTED_SHA" ]]; then
      EXE="$cand"
      break
    fi
  fi
done
if [[ -z "$EXE" ]]; then
  echo "[1] Building pinned serial oracle in worktree..."
  nice -n 19 taskset -c "$SWG_CPUS" "$ROOT/scripts/build_oracle.sh" serial
  EXE="$ROOT/oracle/build/serial/swan.exe"
  GOT_SHA="$(sha256sum "$EXE" | awk '{print $1}')"
  [[ "$GOT_SHA" == "$EXPECTED_SHA" ]] || { echo "Oracle sha mismatch: $GOT_SHA != $EXPECTED_SHA" >&2; exit 1; }
fi
echo "[1] Oracle pinned: $EXE ($EXPECTED_SHA)"

FMA_COUNT="$(objdump -d "$EXE" | { grep -i -E '\bv?fn?(madd|msub|maddsub|msubadd)' || true; } | wc -l)"
[[ "$FMA_COUNT" -eq 0 ]] || { echo "Unexpected FMA count in swan.exe: $FMA_COUNT" >&2; exit 1; }

LIBM_PATH="$(ldd "$EXE" | awk '/libm\.so\.6/{print $3}')"
LIBGF_PATH="$(ldd "$EXE" | awk '/libgfortran\.so\.5/{print $3}')"
GOT_LIBM_SHA="$(sha256sum "$LIBM_PATH" | awk '{print $1}')"
GOT_LIBGF_SHA="$(sha256sum "$LIBGF_PATH" | awk '{print $1}')"
[[ "$GOT_LIBM_SHA" == "$EXPECTED_LIBM_SHA" ]] || { echo "K6 libm_sha256 mismatch: $GOT_LIBM_SHA != $EXPECTED_LIBM_SHA" >&2; exit 1; }
[[ "$GOT_LIBGF_SHA" == "$EXPECTED_LIBGF_SHA" ]] || { echo "K6 libgfortran_sha256 mismatch: $GOT_LIBGF_SHA != $EXPECTED_LIBGF_SHA" >&2; exit 1; }

gcc -O2 -Wall -Wextra "$ROOT/tests/math/check_libm_pin.c" -o "$WORK/check_libm_pin" -ldl -lm
"$WORK/check_libm_pin" "$PIN_FILE" | tee "$WORK/k6_pin.log"
# The DSO whose symbols were resolved and name-checked must be the file whose sha256 is pinned.
PIN_DSOS="$(sed -n 's/^ifunc_.* dso=\([^ ]*\) offset=.*/\1/p' "$WORK/k6_pin.log" | sort -u)"
[[ -n "$PIN_DSOS" && "$(realpath "$PIN_DSOS")" == "$(realpath "$LIBM_PATH")" ]] || {
  echo "K6: IFUNC targets resolved in '$PIN_DSOS', not in the pinned $LIBM_PATH" >&2; exit 1; }
[[ "$(grep -c '^ifunc_' "$WORK/k6_pin.log")" -eq 5 ]] || { echo "K6: expected 5 ifunc lines" >&2; exit 1; }

# K6 negatives (finding 5): wrong symbol name, trailing garbage, empty hex, wrong offset, MXCSR garbage,
# duplicate key. Each mutated pin file must be rejected with rc=1 and its own diagnostic.
pin_negative() {
  local name="$1" sed_expr="$2" pat="$3"
  sed "$sed_expr" "$PIN_FILE" > "$WORK/pin_$name.txt"
  ! cmp -s "$PIN_FILE" "$WORK/pin_$name.txt" || { echo "pin negative $name: mutation was a no-op" >&2; exit 1; }
  expect_fail "pin.$name" 1 "$pat" "$WORK/pin_$name.log" -- "$WORK/check_libm_pin" "$WORK/pin_$name.txt" || exit 1
  rm -f "$WORK/pin_$name.txt"
}
pin_negative bad_name 's|^ifunc_powf: .*|ifunc_powf: __powf_sse2@0x108df0|' \
  "^FAIL: ifunc_powf pinned symbol name '__powf_sse2' is not a function symbol at offset 0x108df0 "
pin_negative trailing_garbage 's|^\(ifunc_powf: .*\)$|\1garbage|' \
  '^FAIL: malformed pin ifunc_powf=__powf_fma@0x108df0garbage '
pin_negative empty_hex 's|^ifunc_powf: .*|ifunc_powf: __powf_fma@0x|' \
  '^FAIL: malformed pin ifunc_powf=__powf_fma@0x '
pin_negative bad_offset 's|^ifunc_powf: .*|ifunc_powf: __powf_fma@0x108df1|' \
  '^FAIL: ifunc_powf resolved offset 0x108df0 != pinned 0x108df1!$'
pin_negative mxcsr_garbage 's|^\(mxcsr_control: .*\)$|\1zz|' \
  '^FAIL: malformed pin mxcsr_control=0x1f80zz '
pin_negative duplicate_key '/^ifunc_powf: /p' \
  '^FAIL: duplicate ifunc_powf in '
echo "[1] K6 pin negatives: 6/6 rejected (symbol name, trailing garbage, empty hex, offset, MXCSR, duplicate)."

# K6 pin byte strictness (Astra pass-3 finding 5): a pin value followed by an embedded CR (0x0d) or NUL
# (0x00) and `garbage` must be rejected (rc=1, exact diagnostic); the valid pin with LF and with CRLF line
# ends must pass (rc=0) with the output of the run above. Shell-fatal checks: they are not written to
# negatives.tsv, whose name list is fixed in tests/math/gate_score.py.
PIN_BYTES_TSV="$WORK/k6_pin_bytes.tsv"
: > "$PIN_BYTES_TSV"
PIN_SIZE="$(wc -c < "$PIN_FILE")"
[[ "$(tr -cd '\000-\010\013-\037\177' < "$PIN_FILE" | wc -c)" -eq 0 ]] || {
  echo "K6: $PIN_FILE itself contains a control byte other than LF/TAB" >&2; exit 1; }
[[ "$(tr -cd '\011' < "$PIN_FILE" | wc -c)" -eq 0 ]] || { echo "K6: $PIN_FILE contains a TAB" >&2; exit 1; }
LOGF_LINE="$(grep -n '^ifunc_logf: ' "$PIN_FILE" | cut -d: -f1)"
[[ "$LOGF_LINE" =~ ^[0-9]+$ ]] || { echo "K6: no unique ifunc_logf line in $PIN_FILE" >&2; exit 1; }
LOGF_TEXT="$(sed -n "${LOGF_LINE}p" "$PIN_FILE")"
[[ "$LOGF_TEXT" == "ifunc_logf: __logf_fma@0x1086d0" ]] || { echo "K6: unexpected ifunc_logf line '$LOGF_TEXT'" >&2; exit 1; }
# pin_byte_witness <name> <octal byte> <hex byte>: insert <byte>garbage after the valid ifunc_logf value.
pin_byte_witness() {
  local name="$1" oct="$2" hex="$3" rc=0
  local f="$WORK/pin_$name.txt" log="$WORK/pin_$name.log"
  { head -n "$((LOGF_LINE - 1))" "$PIN_FILE"; printf '%s' "$LOGF_TEXT"; printf "\\${oct}garbage\\n"
    tail -n "+$((LOGF_LINE + 1))" "$PIN_FILE"; } > "$f"
  [[ "$(wc -c < "$f")" -eq "$((PIN_SIZE + 8))" && "$(tr -cd "\\${oct}" < "$f" | wc -c)" -eq 1 ]] || {
    echo "pin witness $name: file is not the pin plus byte 0x$hex and 'garbage'" >&2; exit 1; }
  [[ "$(sed -n "${LOGF_LINE}p" "$f" | od -An -v -tx1 | tr -d ' \n')" == \
     "$(printf '%s' "$LOGF_TEXT" | od -An -v -tx1 | tr -d ' \n')${hex}676172626167650a" ]] || {
    echo "pin witness $name: line $LOGF_LINE does not hold the witness bytes" >&2; exit 1; }
  "$WORK/check_libm_pin" "$f" > "$log" 2>&1 || rc=$?
  [[ "$rc" -eq 1 ]] || { echo "pin witness $name: expected rc=1, got rc=$rc!" >&2; tail -n 20 "$log" >&2; exit 1; }
  grep -qE -- "^FAIL: pin file .*: forbidden control byte 0x$hex at line $LOGF_LINE \\(file offset [0-9]+\\); " "$log" || {
    echo "pin witness $name: rc=1 without the control-byte diagnostic!" >&2; tail -n 20 "$log" >&2; exit 1; }
  [[ "$(wc -l < "$log")" -eq 1 ]] || { echo "pin witness $name: the file was parsed past the control byte" >&2; exit 1; }
  printf '%s\trc=%s %s\n' "pin.$name" "$rc" "$(sed 's|pin file .*: |pin file: |' "$log" | cut -c1-200)" >> "$PIN_BYTES_TSV"
  rm -f "$f"
}
# pin_byte_control <name> <file>: a valid pin must pass with exactly the output of the stock run.
pin_byte_control() {
  local name="$1" f="$2" rc=0
  local log="$WORK/pin_$name.log"
  "$WORK/check_libm_pin" "$f" > "$log" 2> "$log.err" || rc=$?
  [[ "$rc" -eq 0 ]] || { echo "pin control $name: expected rc=0, got rc=$rc!" >&2; tail -n 20 "$log" "$log.err" >&2; exit 1; }
  cmp -s "$log" "$WORK/k6_pin.log" || { echo "pin control $name: output differs from the stock pin run" >&2; exit 1; }
  printf '%s\trc=%s lines=%s identical_to_stock_run\n' "pin.$name" "$rc" "$(wc -l < "$log")" >> "$PIN_BYTES_TSV"
}
pin_byte_witness embedded_cr_garbage 015 0d
pin_byte_witness embedded_nul_garbage 000 00
pin_byte_control valid_lf "$PIN_FILE"
sed 's/$/\r/' "$PIN_FILE" > "$WORK/pin_valid_crlf.txt"
[[ "$(tr -cd '\015' < "$WORK/pin_valid_crlf.txt" | wc -c)" -eq "$(wc -l < "$PIN_FILE")" &&
   "$(tr -d '\015' < "$WORK/pin_valid_crlf.txt" | cmp - "$PIN_FILE" && echo same)" == same ]] || {
  echo "pin control valid_crlf: file is not the pin with CRLF line ends" >&2; exit 1; }
pin_byte_control valid_crlf "$WORK/pin_valid_crlf.txt"
rm -f "$WORK/pin_valid_crlf.txt"
[[ "$(wc -l < "$PIN_BYTES_TSV")" -eq 4 ]] || { echo "K6 pin byte checks: expected 4 results" >&2; exit 1; }
echo "[1] K6 pin byte strictness: 2/2 witnesses rejected (embedded 0x0d / 0x00 + garbage after ifunc_logf), 2/2 controls accepted (LF, CRLF)."

ARCHIVE_LIBM="$SWG_DATA/oracle_pin/libm.so.6-glibc2.44-${EXPECTED_LIBM_SHA:0:12}"
if [[ ! -f "$ARCHIVE_LIBM" ]]; then
  mkdir -p "$SWG_DATA/oracle_pin"
  cp -f "$LIBM_PATH" "$ARCHIVE_LIBM"
  (cd "$SWG_DATA/oracle_pin" && sha256sum "$(basename "$ARCHIVE_LIBM")" > SHA256SUMS)
fi
ARCH_SHA="$(sha256sum "$ARCHIVE_LIBM" | awk '{print $1}')"
[[ "$ARCH_SHA" == "$EXPECTED_LIBM_SHA" ]] || { echo "Archived libm sha mismatch: $ARCH_SHA" >&2; exit 1; }
echo "[1] K6 pin verified (libm=$GOT_LIBM_SHA, libgfortran=$GOT_LIBGF_SHA, archive OK)."

# --- 2. Build site-stratified interposer, verify MXCSR preservation, capture Har (+ Can) & real Har iter-2 replay ---
INT_DIR="$WORK/interpose"
mkdir -p "$INT_DIR/har_args" "$INT_DIR/can_args"
gcc -shared -fPIC -O2 -Wall -Wextra -fno-builtin \
  -Wl,--version-script="$ROOT/tests/math/interpose_libm.map" \
  "$ROOT/tests/math/interpose_libm.c" -o "$INT_DIR/libinterpose.so" -ldl
gcc -O2 -Wall -Wextra -fno-builtin "$ROOT/tests/math/test_interpose_mxcsr.c" -o "$INT_DIR/test_mxcsr" -lm
"$INT_DIR/test_mxcsr" > "$INT_DIR/mxcsr_plain.log"
LD_PRELOAD="$INT_DIR/libinterpose.so" "$INT_DIR/test_mxcsr" > "$INT_DIR/mxcsr_int.log"
cmp -s "$INT_DIR/mxcsr_plain.log" "$INT_DIR/mxcsr_int.log" || {
  echo "Interposer corrupted MXCSR on powf(minsub,+0)!" >&2
  cat "$INT_DIR/mxcsr_plain.log" "$INT_DIR/mxcsr_int.log" >&2
  exit 1
}
echo "[2] Interposer MXCSR preservation verified: $(cat "$INT_DIR/mxcsr_int.log")"

check_interpose_header() {
  local tsv="$1" label="$2"
  local hdr
  hdr="$(head -n 1 "$tsv")"
  echo "$hdr" | grep -q "mxcsr_init=0x00001f80" || { echo "$label: bad mxcsr_init: $hdr" >&2; exit 1; }
  echo "$hdr" | grep -q "overflow=0" || { echo "$label: nonzero table overflow: $hdr" >&2; exit 1; }
  echo "$hdr" | grep -q "write_errors=0" || { echo "$label: nonzero write_errors: $hdr" >&2; exit 1; }
  local mf
  mf="$(echo "$hdr" | sed -n 's/.*mxcsr_fini=0x\([0-9a-fA-F]*\).*/\1/p')"
  local ctrl=$(( 0x$mf & 0xffc0 ))
  [[ "$ctrl" -eq $((0x1f80)) ]] || { echo "$label: mxcsr_fini control bits changed: 0x$mf" >&2; exit 1; }
}

rm -rf "$INT_DIR/har_ref" "$INT_DIR/har_int"
python3 "$ROOT/oracle/tools/caseman.py" stage haringvliet01 "$INT_DIR/har_ref"
python3 "$ROOT/oracle/tools/caseman.py" stage haringvliet01 "$INT_DIR/har_int"

echo "[2a] Running haringvliet01 plain & site-stratified interposed..."
(cd "$INT_DIR/har_ref" && timeout 180 nice -n 19 taskset -c "$SWG_CPUS" "$EXE" > console.log 2>&1)
(cd "$INT_DIR/har_int" && \
  timeout 240 nice -n 19 taskset -c "$SWG_CPUS" \
  env LD_PRELOAD="$INT_DIR/libinterpose.so" \
      SWG_INTERPOSE_OUT="$INT_DIR/har_calls.tsv" \
      SWG_INTERPOSE_ARGS_DIR="$INT_DIR/har_args" \
      SWG_INTERPOSE_SITE_MAX=16384 \
      SWG_INTERPOSE_SITE_WARM=1024 \
      SWG_INTERPOSE_SITE_STRIDE=512 \
      SWG_INTERPOSE_RARE_MAX=4096 \
      "$EXE" > console.log 2>&1)

HAR_SHA_REF="$(sha256sum "$INT_DIR/har_ref/swg_final.hot" | awk '{print $1}')"
HAR_SHA_INT="$(sha256sum "$INT_DIR/har_int/swg_final.hot" | awk '{print $1}')"
[[ "$HAR_SHA_REF" == "$HAR_SHA_INT" ]] || { echo "Haringvliet hotfile mismatch!" >&2; exit 1; }
cmp -s "$INT_DIR/har_ref/swg_final.hot" "$INT_DIR/har_int/swg_final.hot"
check_interpose_header "$INT_DIR/har_calls.tsv" "haringvliet01"
HAR_CALLS="$(tail -n +3 "$INT_DIR/har_calls.tsv" | awk -F'\t' '{s+=$6} END{print s+0}')"
HAR_MXCSR="$(head -n 1 "$INT_DIR/har_calls.tsv")"
[[ "$HAR_CALLS" -eq 164105127 ]] || { echo "Unexpected Haringvliet call count: $HAR_CALLS != 164105127" >&2; exit 1; }
rm -rf "$INT_DIR/har_ref" "$INT_DIR/har_int"
echo "[2a] Haringvliet hotfile BIT-IDENTICAL ($HAR_SHA_REF), calls=$HAR_CALLS"

CAN_SHA_REF=""
CAN_SHA_INT=""
CAN_CALLS=0
DECKS=(har)
DECK_FLAGS=(--deck=har:"$INT_DIR/har_args")
DECK_TSVS=(--deck-tsv=har="$INT_DIR/har_calls.tsv")
if [[ "$FAST" -eq 0 ]]; then
  rm -rf "$INT_DIR/can_ref" "$INT_DIR/can_int"
  python3 "$ROOT/oracle/tools/caseman.py" stage canairy_parent "$INT_DIR/can_ref"
  python3 "$ROOT/oracle/tools/caseman.py" stage canairy_parent "$INT_DIR/can_int"
  echo "[2b] Running canairy_parent plain & site-stratified interposed..."
  (cd "$INT_DIR/can_ref" && timeout 300 nice -n 19 taskset -c "$SWG_CPUS" "$EXE" > console.log 2>&1)
  (cd "$INT_DIR/can_int" && \
    timeout 360 nice -n 19 taskset -c "$SWG_CPUS" \
    env LD_PRELOAD="$INT_DIR/libinterpose.so" \
        SWG_INTERPOSE_OUT="$INT_DIR/can_calls.tsv" \
        SWG_INTERPOSE_ARGS_DIR="$INT_DIR/can_args" \
        SWG_INTERPOSE_SITE_MAX=16384 \
        SWG_INTERPOSE_SITE_WARM=1024 \
        SWG_INTERPOSE_SITE_STRIDE=1024 \
        SWG_INTERPOSE_RARE_MAX=4096 \
        "$EXE" > console.log 2>&1)
  CAN_SHA_REF="$(sha256sum "$INT_DIR/can_ref/swg_final.hot" | awk '{print $1}')"
  CAN_SHA_INT="$(sha256sum "$INT_DIR/can_int/swg_final.hot" | awk '{print $1}')"
  [[ "$CAN_SHA_REF" == "$CAN_SHA_INT" ]] || { echo "Canairy hotfile mismatch!" >&2; exit 1; }
  cmp -s "$INT_DIR/can_ref/swg_final.hot" "$INT_DIR/can_int/swg_final.hot"
  check_interpose_header "$INT_DIR/can_calls.tsv" "canairy_parent"
  CAN_CALLS="$(tail -n +3 "$INT_DIR/can_calls.tsv" | awk -F'\t' '{s+=$6} END{print s+0}')"
  [[ "$CAN_CALLS" -eq 328833978 ]] || { echo "Unexpected Canairy call count: $CAN_CALLS != 328833978" >&2; exit 1; }
  rm -rf "$INT_DIR/can_ref" "$INT_DIR/can_int"
  DECKS+=(can)
  DECK_FLAGS+=(--deck=can:"$INT_DIR/can_args")
  DECK_TSVS+=(--deck-tsv=can="$INT_DIR/can_calls.tsv")
  echo "[2b] Canairy hotfile BIT-IDENTICAL ($CAN_SHA_REF), calls=$CAN_CALLS"
fi

echo "[2c] Capturing real Haringvliet iteration-2 serial replay (bit-identical observer)..."
HAR_REPLAY="$WORK/har_iter2.bin"
nice -n 19 taskset -c "$SWG_CPUS" python3 "$ROOT/tests/math/har_observer.py" \
  --root "$ROOT" \
  --serial-dir "$(dirname "$EXE")" \
  --work "$WORK" \
  --out "$HAR_REPLAY" \
  --ref-hot-sha "$HAR_SHA_REF"

# Pre-registered hot call sites (finding 3): every site must be present with >= 1000 recorded calls in
# EACH deck that executes it; a requirement is bound to one deck and never satisfied by another deck.
# expf@0xdbaed is not executed by canairy_parent (asserted below from its call table). The scorer
# additionally requires every site with >= 100000 calls on a deck to have >= 1000 records and the
# record count of every site to equal the interposer's own capture count.
HOT_SITES=(
  powf:0xccfeb powf:0xcd029 powf:0xcc993 powf:0xe5728 powf:0xd16f9 powf:0xe3ea4 powf:0xe3ef6
  tanhf:0xccf6d tanhf:0xccfc1 tanhf:0xb3372 tanhf:0xb3a69 tanhf:0xb3f00
  expf:0xc953e expf:0xdbaed logf:0xe3fa6 sinf:0xe56e0
)
CAN_NOT_EXECUTED=(expf:0xdbaed)
SITE_REQS=()
SCORE_REQS=()
for deck in "${DECKS[@]}"; do
  for site in "${HOT_SITES[@]}"; do
    if [[ "$deck" == can && " ${CAN_NOT_EXECUTED[*]} " == *" $site "* ]]; then
      if awk -F'\t' -v fn="${site%%:*}" -v off="${site##*:}" 'NR>2 && $1==fn && $3==off {f=1} END{exit !f}' \
           "$INT_DIR/can_calls.tsv"; then
        echo "canairy_parent executes $site: it must be a required site!" >&2; exit 1
      fi
      continue
    fi
    SITE_REQS+=(--require-deck-site="$deck:$site:1000")
    SCORE_REQS+=(--require="$deck:$site:1000")
  done
done
echo "[2d] ${#SITE_REQS[@]} per-deck hot-site requirements registered for decks: ${DECKS[*]}"

# Negative fixtures (never used for a positive result): capture directories without one hot site and
# replay files with MSC=31 / without DCTA visits.
NEG_DIR="$WORK/negative_fixtures"
rm -rf "$NEG_DIR"; mkdir -p "$NEG_DIR"
python3 "$MUTANTS_PY" drop-sites "$INT_DIR/har_args" "$NEG_DIR/har_no_e3ef6" powf:0xe3ef6
SITE_NEGATIVES=("har_no_e3ef6|har|powf|0xe3ef6")
if [[ "$FAST" -eq 0 ]]; then
  python3 "$MUTANTS_PY" drop-sites "$INT_DIR/can_args" "$NEG_DIR/can_no_ccfeb" powf:0xccfeb
  python3 "$MUTANTS_PY" drop-sites "$INT_DIR/can_args" "$NEG_DIR/can_no_e3ef6" powf:0xe3ef6
  SITE_NEGATIVES+=("can_no_ccfeb|can|powf|0xccfeb" "can_no_e3ef6|can|powf|0xe3ef6")
fi
python3 "$MUTANTS_PY" replay "$HAR_REPLAY" "$NEG_DIR/har_msc31.bin" msc31
python3 "$MUTANTS_PY" replay "$HAR_REPLAY" "$NEG_DIR/har_no_dcta.bin" no_dcta
# deck flags with one deck's capture directory replaced by a mutated one
deck_flags_with() {
  local swap_deck="$1" swap_dir="$2" d
  for d in "${DECKS[@]}"; do
    if [[ "$d" == "$swap_deck" ]]; then echo "--deck=$d:$swap_dir"; else echo "--deck=$d:$INT_DIR/${d}_args"; fi
  done
}

# --- 3. Check NUMERIC.md ---
NUMERIC_MD="$ROOT/docs/measurements/NUMERIC.md"
[[ -f "$NUMERIC_MD" ]] || { echo "Missing $NUMERIC_MD" >&2; exit 1; }
for kw in "__expf_fma" "__powf_fma" "__logf_fma" "__sinf_fma" "tanhf" "0x1f80" \
          "swancom2.ftn:2583" "swancom2.ftn:2590" "swancom3.ftn:430" "swancom3.ftn:2595" \
          "swanser.ftn:717" "swancom1.ftn:5835" "SwanIEM.ftn90:915" "wrspec_+0x26d" "ADR-0005"; do
  grep -q "$kw" "$NUMERIC_MD" || { echo "NUMERIC.md missing required token: $kw" >&2; exit 1; }
done
git -C "$ROOT" diff --check origin/main...HEAD 2>/dev/null || git -C "$ROOT" diff --check
echo "[3] NUMERIC.md schema, provenance citations & diff hygiene verified."

# --- 4. Build cpu, cpu-asan, cuda presets (separate strict & prod AOT benchmark targets) ---
echo "[4] Building cpu, cpu-asan, and cuda presets..."
nice -n 19 taskset -c "$SWG_CPUS" cmake -S "$ROOT" --preset cpu -DSWG_BUILD_HOST=OFF
nice -n 19 taskset -c "$SWG_CPUS" cmake --build "$ROOT/build/cpu" --target test_math_cpu test_capsule test_sched test_arena test_abi test_probe -j "$NTHREADS"
nice -n 19 taskset -c "$SWG_CPUS" ctest --test-dir "$ROOT/build/cpu" --output-on-failure

nice -n 19 taskset -c "$SWG_CPUS" cmake -S "$ROOT" --preset cpu-asan -DSWG_BUILD_HOST=OFF
nice -n 19 taskset -c "$SWG_CPUS" cmake --build "$ROOT/build/cpu-asan" --target test_math_cpu -j "$NTHREADS"

nice -n 19 taskset -c "$SWG_CPUS" cmake -S "$ROOT" --preset cuda -DSWG_BUILD_HOST=OFF
nice -n 19 taskset -c "$SWG_CPUS" cmake --build "$ROOT/build/cuda" --target test_math_cuda bench_math_cuda_strict bench_math_cuda_prod -j "$NTHREADS"

STRICT_BUILD_ID="$(readelf -n "$ROOT/build/cuda/tests/math/bench_math_cuda_strict" | awk '/Build ID:/{print $3}')"
PROD_BUILD_ID="$(readelf -n "$ROOT/build/cuda/tests/math/bench_math_cuda_prod" | awk '/Build ID:/{print $3}')"
[[ -n "$STRICT_BUILD_ID" && -n "$PROD_BUILD_ID" && "$STRICT_BUILD_ID" != "$PROD_BUILD_ID" ]] || {
  echo "Distinct strict/prod ELF Build IDs required! strict=$STRICT_BUILD_ID prod=$PROD_BUILD_ID" >&2; exit 1;
}
PROD_WCAP_FP64="$(cuobjdump -sass "$ROOT/build/cuda/tests/math/bench_math_cuda_prod" \
  | awk '/Function : .*swcap_westhuysen/,/^$/' \
  | { grep -E '\b(DADD|DMUL|DFMA|F2F\.F64|F2F\.F32\.F64)\b' || true; } | wc -l)"
[[ "$PROD_WCAP_FP64" -eq 0 ]] || { echo "Prod WCAP SASS contains FP64 ops: $PROD_WCAP_FP64" >&2; exit 1; }
echo "[4] Distinct AOT build IDs verified (strict=$STRICT_BUILD_ID, prod=$PROD_BUILD_ID, prod_wcap_fp64=0)."

# --- 5. CPU verification (exhaustive 2^32 raw-bit on 4 unary + recorded/stress powf + powi + regressions) ---
CPU_MODE_ARGS=(--threads="$NTHREADS")
CUDA_MODE_ARGS=(--threads="$NTHREADS")
REPEATS=11
if [[ "$FAST" -eq 1 ]]; then
  CPU_MODE_ARGS+=(--quick)
  CUDA_MODE_ARGS+=(--quick)
  REPEATS=5
fi

echo "[5a] Running CPU strict verification (fast=$FAST)..."
nice -n 19 taskset -c "$SWG_CPUS" "$ROOT/build/cpu/tests/math/test_math_cpu" \
  "${CPU_MODE_ARGS[@]}" "${DECK_FLAGS[@]}" "${SITE_REQS[@]}" | tee "$WORK/cpu_strict.log"
echo "[5b] Running CPU-ASan/UBSan verification..."
nice -n 19 taskset -c "$SWG_CPUS" "$ROOT/build/cpu-asan/tests/math/test_math_cpu" \
  --quick "${DECK_FLAGS[@]}" "${SITE_REQS[@]}" > "$WORK/cpu_asan.log"

echo "[5c] CPU per-deck site negatives (a hot site removed from ONE deck must fail closed)..."
for neg in "${SITE_NEGATIVES[@]}"; do
  IFS='|' read -r nname ndeck nfn noff <<< "$neg"
  mapfile -t NEG_DECK_FLAGS < <(deck_flags_with "$ndeck" "$NEG_DIR/$nname")
  expect_fail "cpu.site.$nname" 2 "^# deck_site_check deck=$ndeck fn=$nfn site=$noff got=0 min=1000 FAIL\$" \
    "$WORK/cpu_site_$nname.log" -- \
    nice -n 19 taskset -c "$SWG_CPUS" "$ROOT/build/cpu/tests/math/test_math_cpu" \
    --quick --threads="$NTHREADS" "${NEG_DECK_FLAGS[@]}" "${SITE_REQS[@]}" || exit 1
  grep -qx 'RESULT=SITE_COVERAGE_FAIL' "$WORK/cpu_site_$nname.log" || { echo "cpu.site.$nname: no SITE_COVERAGE_FAIL" >&2; exit 1; }
  [[ "$(grep -c ' FAIL$' "$WORK/cpu_site_$nname.log")" -eq 1 ]] || { echo "cpu.site.$nname: more than the removed site failed" >&2; exit 1; }
done
echo "[5c] ${#SITE_NEGATIVES[@]}/${#SITE_NEGATIVES[@]} CPU per-deck site negatives failed closed."

# --- 6. CPU mutants (MUST exit 1 with exact expected numeric failure diagnostic!) ---
echo "[6] Running CPU mutants with exact diagnostic assertions..."
# check_mutant_diag <label> <kind> <rc> <log>: the mutant must exit 1 with exactly ONE result line
#   RESULT=FAIL ((strict_)bad=B exact=E nan_vs_num=N nan_payload=P neg0=Z frozen_(gpu_)ok=F)
# whose counters show the failure class of THIS mutant and no other (finding 4):
#   table1ulp    : E>0, N=0, P=0, Z=0, F=0, B=E      (pure 1-ULP value errors + frozen table caught)
#   nan_to_zero  : N>0, E=0, P=0, Z=0, F=1, B=N      (pure NaN-vs-number)
#   negzero_flip : Z>0, E=Z, N=0, P=0, F=1, B=E      (pure signed-zero flips)
check_mutant_diag() {
  local label="$1" kind="$2" rc="$3" log="$4"
  local re='^RESULT=FAIL \((strict_)?bad=([0-9]+) exact=([0-9]+) nan_vs_num=([0-9]+) nan_payload=([0-9]+) neg0=([0-9]+) frozen_(gpu_)?ok=([01])\)$'
  if [[ "$rc" -ne 1 ]]; then
    echo "Mutant $label expected exit 1 (numeric fail), got rc=$rc!" >&2; return 1
  fi
  if [[ "$(grep -c '^RESULT=' "$log")" -ne 1 ]]; then
    echo "Mutant $label: expected exactly one RESULT line!" >&2; return 1
  fi
  local line; line="$(grep '^RESULT=' "$log")"
  if ! [[ "$line" =~ $re ]]; then
    echo "Mutant $label: unparsable diagnostic: $line" >&2; return 1
  fi
  local B="${BASH_REMATCH[2]}" E="${BASH_REMATCH[3]}" N="${BASH_REMATCH[4]}" P="${BASH_REMATCH[5]}" \
        Z="${BASH_REMATCH[6]}" F="${BASH_REMATCH[8]}"
  local ok=0
  case "$kind" in
    table1ulp)    [[ "$E" -gt 0 && "$N" -eq 0 && "$P" -eq 0 && "$Z" -eq 0 && "$F" -eq 0 && "$B" -eq "$E" ]] && ok=1 ;;
    nan_to_zero)  [[ "$N" -gt 0 && "$E" -eq 0 && "$P" -eq 0 && "$Z" -eq 0 && "$F" -eq 1 && "$B" -eq "$N" ]] && ok=1 ;;
    negzero_flip) [[ "$Z" -gt 0 && "$E" -eq "$Z" && "$N" -eq 0 && "$P" -eq 0 && "$F" -eq 1 && "$B" -eq "$E" ]] && ok=1 ;;
  esac
  if [[ "$ok" -ne 1 ]]; then
    echo "Mutant $label ($kind): wrong failure class: $line" >&2; return 1
  fi
  MUTANT_DIAG_LINE="$line"
}

# Self-test of the diagnostic parser: wrong-class lines (incl. the pass-2 witness that the old regex
# accepted for table1ulp) must be rejected, the genuine line of each class accepted.
diag_selftest() {
  local t="$WORK/diag_selftest.log" n_ok=0 n_rej=0 kind line
  while IFS='|' read -r want kind rc line; do
    printf '%s\n' "$line" > "$t"
    if check_mutant_diag "selftest" "$kind" "$rc" "$t" 2> /dev/null; then got=accept; else got=reject; fi
    [[ "$got" == "$want" ]] || { echo "diag selftest: expected $want for [$kind rc=$rc] $line" >&2; return 1; }
    if [[ "$want" == accept ]]; then n_ok=$((n_ok + 1)); else n_rej=$((n_rej + 1)); fi
  done << 'DIAGEOF'
accept|table1ulp|1|RESULT=FAIL (bad=1 exact=1 nan_vs_num=0 nan_payload=0 neg0=0 frozen_ok=0)
accept|table1ulp|1|RESULT=FAIL (strict_bad=7 exact=7 nan_vs_num=0 nan_payload=0 neg0=0 frozen_gpu_ok=0)
reject|table1ulp|1|RESULT=FAIL (bad=101 exact=2 nan_vs_num=99 nan_payload=0 neg0=0 frozen_ok=0)
reject|table1ulp|1|RESULT=FAIL (bad=3 exact=2 nan_vs_num=0 nan_payload=1 neg0=0 frozen_ok=0)
reject|table1ulp|1|RESULT=FAIL (bad=2 exact=2 nan_vs_num=0 nan_payload=0 neg0=1 frozen_ok=0)
reject|table1ulp|1|RESULT=FAIL (bad=2 exact=2 nan_vs_num=0 nan_payload=0 neg0=0 frozen_ok=1)
reject|table1ulp|1|RESULT=FAIL (bad=0 exact=0 nan_vs_num=0 nan_payload=0 neg0=0 frozen_ok=0)
reject|table1ulp|2|RESULT=FAIL (bad=1 exact=1 nan_vs_num=0 nan_payload=0 neg0=0 frozen_ok=0)
reject|table1ulp|1|RESULT=FAIL (bad=1 exact=1 nan_vs_num=0 nan_payload=0 neg0=0 frozen_ok=0) trailing
reject|table1ulp|1|RESULT=PASS
accept|nan_to_zero|1|RESULT=FAIL (bad=539413 exact=0 nan_vs_num=539413 nan_payload=0 neg0=0 frozen_ok=1)
reject|nan_to_zero|1|RESULT=FAIL (bad=5 exact=0 nan_vs_num=5 nan_payload=0 neg0=2 frozen_ok=1)
reject|nan_to_zero|1|RESULT=FAIL (bad=9 exact=4 nan_vs_num=5 nan_payload=0 neg0=0 frozen_ok=1)
reject|nan_to_zero|1|RESULT=FAIL (bad=4 exact=4 nan_vs_num=0 nan_payload=0 neg0=0 frozen_ok=1)
reject|nan_to_zero|1|RESULT=FAIL (bad=5 exact=0 nan_vs_num=5 nan_payload=0 neg0=0 frozen_ok=0)
accept|negzero_flip|1|RESULT=FAIL (strict_bad=410 exact=410 nan_vs_num=0 nan_payload=0 neg0=410 frozen_gpu_ok=1)
reject|negzero_flip|1|RESULT=FAIL (bad=411 exact=410 nan_vs_num=1 nan_payload=0 neg0=410 frozen_ok=1)
reject|negzero_flip|1|RESULT=FAIL (bad=410 exact=410 nan_vs_num=0 nan_payload=0 neg0=0 frozen_ok=1)
reject|negzero_flip|1|RESULT=FAIL (bad=500 exact=500 nan_vs_num=0 nan_payload=0 neg0=410 frozen_ok=1)
DIAGEOF
  rm -f "$t"
  [[ "$n_ok" -eq 4 && "$n_rej" -eq 15 ]] || { echo "diag selftest: ran $n_ok accept / $n_rej reject cases" >&2; return 1; }
  printf 'diag.selftest\t%s accepted, %s wrong-class lines rejected\n' "$n_ok" "$n_rej" >> "$NEG_TSV"
}
diag_selftest || exit 1
echo "[6] Mutant diagnostic parser self-test: 4 genuine lines accepted, 15 wrong-class lines rejected."

for m in table1ulp nan_to_zero negzero_flip; do
  rc=0
  nice -n 19 taskset -c "$SWG_CPUS" "$ROOT/build/cpu/tests/math/test_math_cpu" \
    --quick --threads="$NTHREADS" --mutant="$m" > "$WORK/cpu_mutant_$m.log" 2>&1 || rc=$?
  check_mutant_diag "cpu.$m" "$m" "$rc" "$WORK/cpu_mutant_$m.log" || { tail -n 20 "$WORK/cpu_mutant_$m.log" >&2; exit 1; }
  printf 'cpu.%s\trc=%s %s\n' "$m" "$rc" "$MUTANT_DIAG_LINE" >> "$NEG_TSV"
done
echo "[6] All 3/3 CPU mutants KILLED with exact numeric diagnostics."

# --- 7. Locked GPU verification + idle-preflighted AOT strict/prod benchmarks + GPU negatives ---
echo "[7] Running GPU verification, idle preflight, AOT benchmarks & negatives under scripts/gpu_run.sh..."
CUDA_ACC_JSON="$WORK/cuda_accuracy.json"
CUDA_BENCH_STRICT_JSON="$WORK/cuda_bench_strict.json"
CUDA_BENCH_PROD_JSON="$WORK/cuda_bench_prod.json"
IDLE_LOG="$WORK/idle_preflight.txt"
rm -f "$CUDA_ACC_JSON" "$CUDA_BENCH_STRICT_JSON" "$CUDA_BENCH_PROD_JSON" "$IDLE_LOG" "$WORK"/gpu_neg_*

# Argument lists for the GPU section (one argument per line; arrays do not cross the lock wrapper).
printf '%s\n' "${CUDA_MODE_ARGS[@]}" "${DECK_FLAGS[@]}" "${SITE_REQS[@]}" > "$WORK/gpu_args_acc.txt"
for neg in "${SITE_NEGATIVES[@]}"; do
  IFS='|' read -r nname ndeck nfn noff <<< "$neg"
  { printf '%s\n' --quick --threads="$NTHREADS"; deck_flags_with "$ndeck" "$NEG_DIR/$nname"; printf '%s\n' "${SITE_REQS[@]}"; } \
    > "$WORK/gpu_args_site_$nname.txt"
done
printf '%s\n' "${SITE_NEGATIVES[@]%%|*}" > "$WORK/gpu_site_negatives.txt"

cat > "$WORK/gpu_section.sh" << 'GPUEOF'
#!/usr/bin/env bash
# GPU section of scripts/gate_m1b_math.sh (generated; runs under scripts/gpu_run.sh).
set -euo pipefail
export LC_ALL=C
RUN=(nice -n 19 taskset -c "$SWG_CPUS")
BIN="$ROOT/build/cuda/tests/math"

mapfile -t ACC_ARGS < "$WORK/gpu_args_acc.txt"
"${RUN[@]}" "$BIN/test_math_cuda" "${ACC_ARGS[@]}" --json-out="$CUDA_ACC_JSON" | tee "$WORK/cuda_strict.log"

# Idle GPU preflight immediately before timing (3 consecutive util==0% samples & gjs absent)
apps="$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader)"
echo "apps: $apps" > "$IDLE_LOG"
if echo "$apps" | grep -qE "/gjs(-console)?,"; then
  echo "ERROR: desktop gjs compositor active before timing: $apps" >&2
  exit 75
fi
consec=0
for attempt in $(seq 1 50); do
  sample="$(nvidia-smi --query-gpu=utilization.gpu,clocks.gr,pstate --format=csv,noheader,nounits)"
  util="$(echo "$sample" | awk -F, '{gsub(/ /,"",$1); print $1}')"
  echo "sample_$attempt: $sample" >> "$IDLE_LOG"
  if [[ "$util" -eq 0 ]]; then
    consec=$((consec + 1))
    if [[ "$consec" -ge 3 ]]; then break; fi
  else
    consec=0
  fi
  sleep 0.2
done
if [[ "$consec" -lt 3 ]]; then
  echo "ERROR: GPU failed 3-sample 0% utilization idle preflight!" >&2
  cat "$IDLE_LOG" >&2
  exit 75
fi
echo "[7] Idle preflight OK (3 consecutive 0% util samples, gjs absent)."

# Separate AOT binaries for strict and prod on the real Haringvliet iter-2 replay (timed)
"${RUN[@]}" "$BIN/bench_math_cuda_strict" --replay="$HAR_REPLAY" --repeats="$REPEATS" \
  --json-out="$CUDA_BENCH_STRICT_JSON" | tee "$WORK/cuda_bench_strict.log"
"${RUN[@]}" "$BIN/bench_math_cuda_prod" --replay="$HAR_REPLAY" --repeats="$REPEATS" \
  --json-out="$CUDA_BENCH_PROD_JSON" | tee "$WORK/cuda_bench_prod.log"

# Negatives: only run and record here (log + .rc); the gate verifies rc and diagnostic afterwards.
neg() {
  local name="$1"; shift
  local rc=0
  "${RUN[@]}" "$@" > "$WORK/gpu_neg_$name.log" 2>&1 || rc=$?
  echo "$rc" > "$WORK/gpu_neg_$name.rc"
}
for m in table1ulp nan_to_zero negzero_flip; do
  neg "mutant_$m" "$BIN/test_math_cuda" --quick --threads="$NTHREADS" --mutant="$m"
done
for m in zero_flat skip_flat zero_timed; do
  neg "bench_strict_$m" "$BIN/bench_math_cuda_strict" --replay="$HAR_REPLAY" --repeats=3 --mutant="$m"
done
neg "bench_prod_zero_flat" "$BIN/bench_math_cuda_prod" --replay="$HAR_REPLAY" --repeats=3 --mutant=zero_flat
neg "replay_msc31" "$BIN/bench_math_cuda_strict" --replay="$NEG_DIR/har_msc31.bin" --repeats=3
neg "replay_no_dcta" "$BIN/bench_math_cuda_strict" --replay="$NEG_DIR/har_no_dcta.bin" --repeats=3
while read -r nname; do
  mapfile -t NEG_ARGS < "$WORK/gpu_args_site_$nname.txt"
  neg "site_$nname" "$BIN/test_math_cuda" "${NEG_ARGS[@]}"
done < "$WORK/gpu_site_negatives.txt"
GPUEOF

ROOT="$ROOT" WORK="$WORK" NEG_DIR="$NEG_DIR" HAR_REPLAY="$HAR_REPLAY" REPEATS="$REPEATS" NTHREADS="$NTHREADS" \
SWG_CPUS="$SWG_CPUS" IDLE_LOG="$IDLE_LOG" CUDA_ACC_JSON="$CUDA_ACC_JSON" \
CUDA_BENCH_STRICT_JSON="$CUDA_BENCH_STRICT_JSON" CUDA_BENCH_PROD_JSON="$CUDA_BENCH_PROD_JSON" \
  "$ROOT/scripts/gpu_run.sh" --label m1b-math --timeout 900 -- bash "$WORK/gpu_section.sh"
echo "[7] GPU verification and idle-preflighted AOT benchmarks done; verifying GPU negatives..."

# verify_recorded <name> <want_rc> <ERE> <gpu_neg basename>: negative recorded by the GPU section
verify_recorded() {
  local name="$1" want_rc="$2" pat="$3" base="$WORK/gpu_neg_$4"
  [[ -f "$base.rc" && -f "$base.log" ]] || { echo "Negative $name: GPU section did not run it!" >&2; return 1; }
  verify_negative "$name" "$want_rc" "$pat" "$base.log" "$(cat "$base.rc")"
}

for m in table1ulp nan_to_zero negzero_flip; do
  [[ -f "$WORK/gpu_neg_mutant_$m.rc" ]] || { echo "GPU mutant $m did not run!" >&2; exit 1; }
  check_mutant_diag "cuda.$m" "$m" "$(cat "$WORK/gpu_neg_mutant_$m.rc")" "$WORK/gpu_neg_mutant_$m.log" \
    || { tail -n 20 "$WORK/gpu_neg_mutant_$m.log" >&2; exit 1; }
  printf 'cuda.%s\trc=1 %s\n' "$m" "$MUTANT_DIAG_LINE" >> "$NEG_TSV"
done

# Flat-residual / timed-output deletion probes (finding 1). The word counts follow from the
# pre-registered census: 622304 checked WCAP words per case, B=1 + B=8 = 9 cases, 2 flat buffers.
SWCAP_WORDS=622304
FLAT_WORDS=$((2 * SWCAP_WORDS * 9))
TIMED_WORDS=$((SWCAP_WORDS * 9))
verify_recorded bench.strict.zero_flat 1 \
  "^RESULT=FAIL \\(profile=strict mutant=zero_flat serial_mismatch=$FLAT_WORDS flat_vs_levels=$FLAT_WORDS unwritten=0 timed_diffs=$FLAT_WORDS count_errors=0\\)\$" \
  bench_strict_zero_flat || exit 1
verify_recorded bench.prod.zero_flat 1 \
  "^RESULT=FAIL \\(profile=prod mutant=zero_flat serial_mismatch=[1-9][0-9]* flat_vs_levels=$FLAT_WORDS unwritten=0 timed_diffs=$FLAT_WORDS count_errors=0\\)\$" \
  bench_prod_zero_flat || exit 1
verify_recorded bench.strict.skip_flat 1 \
  "^RESULT=FAIL \\(profile=strict mutant=skip_flat serial_mismatch=$FLAT_WORDS flat_vs_levels=$FLAT_WORDS unwritten=$FLAT_WORDS timed_diffs=$FLAT_WORDS count_errors=0\\)\$" \
  bench_strict_skip_flat || exit 1
verify_recorded bench.strict.zero_timed 1 \
  "^RESULT=FAIL \\(profile=strict mutant=zero_timed serial_mismatch=0 flat_vs_levels=0 unwritten=0 timed_diffs=$TIMED_WORDS count_errors=0\\)\$" \
  bench_strict_zero_timed || exit 1
# Replay reader / census negatives (findings 2 and 4)
verify_recorded bench.replay_msc31 2 \
  '^ERROR: invalid replay header: msc=31 unsupported \(record and kernel stride is 32\)$' replay_msc31 || exit 1
verify_recorded bench.replay_no_dcta 2 \
  '^ERROR: replay group dcta has no visits \(n=0\)$' replay_no_dcta || exit 1
grep -qx 'RESULT=REPLAY_CENSUS_FAIL' "$WORK/gpu_neg_replay_no_dcta.log" || { echo "no REPLAY_CENSUS_FAIL" >&2; exit 1; }
# Per-deck site negatives on the GPU checker (finding 3)
for neg in "${SITE_NEGATIVES[@]}"; do
  IFS='|' read -r nname ndeck nfn noff <<< "$neg"
  verify_recorded "cuda.site.$nname" 2 "^# deck_site_check deck=$ndeck fn=$nfn site=$noff got=0 min=1000 FAIL\$" \
    "site_$nname" || exit 1
  grep -qx 'RESULT=SITE_COVERAGE_FAIL' "$WORK/gpu_neg_site_$nname.log" || { echo "cuda.site.$nname: no SITE_COVERAGE_FAIL" >&2; exit 1; }
  [[ "$(grep -c ' FAIL$' "$WORK/gpu_neg_site_$nname.log")" -eq 1 ]] || { echo "cuda.site.$nname: more than the removed site failed" >&2; exit 1; }
done
echo "[7] GPU negatives verified: 3 math mutants, 4 flat/timed deletion probes, 2 replay negatives, ${#SITE_NEGATIVES[@]} per-deck site negatives."

# --- 8. Clean scratch, disk check, score (CPU == CUDA raw hashes, replay census, per-deck sites) ---
rm -rf "$INT_DIR/har_args" "$INT_DIR/can_args" "$INT_DIR/libinterpose.so" \
       "$INT_DIR/test_mxcsr" "$WORK/check_libm_pin" "$HAR_REPLAY" "$NEG_DIR"

DISK_OK=1
"$ROOT/scripts/agent/disk_check.sh" || DISK_OK=0
[[ "$DISK_OK" -eq 1 ]] || { echo "disk_check.sh FAILED!" >&2; exit 1; }

echo "[8] ${NEG_TSV}: $(wc -l < "$NEG_TSV") negatives verified. Scoring..."
python3 "$ROOT/tests/math/gate_score.py" \
  --out "$OUT_JSON" --commit "$COMMIT" --dirty "$DIRTY" --fast "$FAST" \
  --exe-sha "$EXPECTED_SHA" --fma-count "$FMA_COUNT" --libm-sha "$GOT_LIBM_SHA" --libgf-sha "$GOT_LIBGF_SHA" \
  --strict-bid "$STRICT_BUILD_ID" --prod-bid "$PROD_BUILD_ID" --prod-wcap-fp64 "$PROD_WCAP_FP64" \
  --har-sha "$HAR_SHA_REF" --har-calls "$HAR_CALLS" --har-mxcsr "$HAR_MXCSR" \
  --can-sha "$CAN_SHA_REF" --can-calls "$CAN_CALLS" \
  --cpu-log "$WORK/cpu_strict.log" --cuda-acc "$CUDA_ACC_JSON" \
  --bench-strict "$CUDA_BENCH_STRICT_JSON" --bench-prod "$CUDA_BENCH_PROD_JSON" \
  --idle-log "$IDLE_LOG" --negatives "$NEG_TSV" "${DECK_TSVS[@]}" "${SCORE_REQS[@]}"
