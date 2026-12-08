#!/usr/bin/env bash
# Run one official SWAN case with a given executable in a fresh directory (lane m0-core helper).
# Usage: [SWG_HOTFILE=1] run_case.sh <exe> <refrac|haringvliet01|f32harin> <outdir>     (outdir is re-created)
# Prints nothing on success; SWAN's own files (PRINT, Errfile, norm_end, outputs) land in <outdir>.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; source "$ROOT/scripts/host.sh"
EXE="$(readlink -f "$1")"; CASE="$2"; OUT="$3"
case "$CASE" in
  refrac)        SRC="$ROOT/external/testcases/refrac/refrac";           DECK=a11refr.swn ;;
  haringvliet01) SRC="$ROOT/external/testcases/haringvliet/haringvliet"; DECK=f31har01.swn ;;
  f32harin)      SRC="$ROOT/external/testcases/f32harin/f32harin";       DECK=f32har01.swn ;;
  *) echo "unknown case $CASE" >&2; exit 2 ;;
esac
[[ -x "$EXE" && -d "$SRC" ]] || { echo "missing exe or case source" >&2; exit 2; }
case "$OUT" in "$SWG_DATA"/*|/tmp/swg_*) ;; *) echo "outdir must be under $SWG_DATA or /tmp/swg_*" >&2; exit 2 ;; esac
rm -rf -- "$OUT"; mkdir -p "$OUT"
# inputs only: the shipped reference outputs (.prt/.tab/.spc/.mat/.vt?/.tbl, norm_end) are not copied,
# so every output file in <outdir> was written by this run
( cd "$SRC" && find . -type f ! -name '*.prt' ! -name '*.tab' ! -name '*.tbl' ! -name '*.spc' ! -name '*.mat' \
    ! -name '*.vts' ! -name '*.vtu' ! -name 'norm_end' ! -name '*.m' ! -name '*.txt' -print0 | cpio -0pdm --quiet "$OUT" )
cp "$SRC/$DECK" "$OUT/INPUT"
# SWG_HOTFILE=1: add an UNFORMATTED hotfile (full-precision final action density; formatted outputs hide
# small errors — m0-oracle FACT 2026-12-05). Exactly one line is inserted before the final STOP.
if [[ "${SWG_HOTFILE:-0}" == 1 ]]; then
  [[ "$(grep -c '^STOP' "$OUT/INPUT")" == 1 ]] || { echo "$CASE: deck has no single STOP line" >&2; exit 2; }
  sed -i "s/^STOP/HOTFILE 'swg_hot' UNFORMATTED\nSTOP/" "$OUT/INPUT"
fi
( cd "$OUT" && nice -n 19 taskset -c "$SWG_CPUS" timeout "${SWG_CASE_TIMEOUT:-600}" "$EXE" > stdout.txt 2> stderr.txt )
[[ -f "$OUT/norm_end" ]] || { echo "$CASE: no norm_end (abnormal end)" >&2; tail -5 "$OUT/PRINT" >&2 || true; exit 1; }
