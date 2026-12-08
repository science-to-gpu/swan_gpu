#!/usr/bin/env bash
# Gate of lane m1b-fixtures (dev-record) -> $SWG_DATA/m1b-fixtures/gate/gate.json.  CPU ONLY: no GPU
# command (CUDA_VISIBLE_DEVICES is empty for every child; scripts/gpu_run.sh is never called).
#
# Usage: scripts/gate_m1b_fixtures.sh [--resume] [--keep]
#   run from a CLEAN checkout (normally a detached worktree at the commit under test); dirty=True fails the gate.
#   SWG_CPUS (default 4,5,10,11) = the lane's CPU set; one case per CPU, nice 19, taskset.
#
# Pre-registered pass (all must hold; every criterion is re-derived from evidence files under the CURRENT snapshot binding
# = commit + oracle executables + generated patches + decks + gate tools, tests/m1b_fixtures/gate.py binding()):
#   1 serial oracle = the pinned reference (exe sha256 bbd80445…, cmake/oracle_pin.txt); every variant attested; builds.ok
#     holds the binding of this snapshot (a resume never reuses builds of another commit / patch / deck / executable)
#   2 oracle/patches/*.patch, oracle/tools/mutant/*.patch, oracle/tools/canary/q[23]-*.patch are exactly what
#     oracle/tools/mkpatch.sh generates from oracle/tools/instrument.py (regenerated in the checkout: still clean)
#   3 parity (oracle/tools/parity.py --srcphase) PASS on the 8 m1b_* decks + refrac, haringvliet01, canairy_parent:
#     inst byte-identical to serial with savepoints OFF, ON (twice, deterministic) and SRC (SWG_SP_SRCPHASE=1)
#   4 sub-source census PASS on every deck (exact record schema, finiteness, mandatory identity, MWCAP applicability,
#     pre-registered witness minimums in tests/m1b_fixtures/expect.json); equal to the committed tests/cases/m1b_*/census.json;
#     the default (ON) file has zero sub-source records and FAILS the census for that reason; corrupt-stream negatives killed
#   5 quirk witnesses Q2 / Q3; poisoning canaries q2poison / q3poison (and q1one / q1zero on ISURF=0 decks) == serial
#   6 access audit WITH code addresses on the 8 new decks: non-empty conflict set, 0 unclassified, every hazard a registered
#     quirk on location + edge + every consumer site + bin; audit negatives (empty set, SWCAP ACTOT RAW, ACTION CAD RAW) killed
#   7 negatives: mutants killed for the intended reason; m1a_refrac backward compatibility; SWG_SP_SRCPHASE parser fails
#     closed (exit 97) with and without a savepoint file; cold all-calm IWCAP=7 control serialises no unassigned moment
#   8 dirty=False, commit bound, scripts/agent/disk_check.sh OK, lane data <= 100 MB after the gate, scratch peak <= 3 GiB,
#     gpu_commands = 0
#   9 resume / summary tamper negatives (tests/m1b_fixtures/tamper.py): deleted / failed / stale / flipped evidence FAILS
set -euo pipefail
export LC_ALL=C
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export SWG_CPUS="${SWG_CPUS:-4,5,10,11}"
source "$ROOT/scripts/host.sh"
export CUDA_VISIBLE_DEVICES=""
RESUME=0; KEEP=0
for a in "$@"; do case "$a" in --resume) RESUME=1 ;; --keep) KEEP=1 ;; *) echo "unknown option $a" >&2; exit 2 ;; esac; done
PY="${SWG_PY:-python3}"; export SWG_PY="$PY"
G="${SWG_DATA:?}/m1b-fixtures/gate"
if [[ $RESUME == 0 ]]; then rm -rf -- "${SWG_DATA:?}/m1b-fixtures/gate"; fi
mkdir -p "$G/logs"
T0=$(date +%s)
COMMIT="$(git rev-parse HEAD)"
DIRTY="$(git status --porcelain --untracked-files=normal | wc -l)"
echo "[gate] m1b-fixtures at $COMMIT dirty_files=$DIRTY cpus=$SWG_CPUS root=$ROOT"
POOL="$SWG_CPUS"

# ---- 2: committed patches == generator output (mkpatch rewrites them in place; the checkout must stay clean)
nice -n 19 taskset -c "$POOL" bash oracle/tools/mkpatch.sh > "$G/logs/mkpatch.log" 2>&1
PATCH_CLEAN="$(git status --porcelain -- oracle/patches oracle/tools/mutant oracle/tools/canary | wc -l)"

# ---- 1: builds (serial/inst by scripts/build_oracle.sh; the lane variants by oracle/tools/build_variant.sh).  The cache
#      builds.ok is bound to (commit, patch hashes, deck hashes, executable hashes): any difference rebuilds everything.
BUILD_OK=1
if [[ $RESUME == 1 && -f "$G/builds.ok" ]] && "$PY" tests/m1b_fixtures/gate.py --check-builds "$G/builds.ok"; then
  echo "[gate] resume: builds.ok matches this snapshot"
else
  rm -f -- "${SWG_DATA:?}/m1b-fixtures/gate/builds.ok"
  { nice -n 19 taskset -c "$POOL" scripts/build_oracle.sh serial && nice -n 19 taskset -c "$POOL" scripts/build_oracle.sh inst; } \
    > "$G/logs/build.log" 2>&1 || BUILD_OK=0
  printf '%s\n' mutant mutsrc q2poison q3poison q1one q1zero audit \
    | xargs -P 4 -I{} sh -c 'nice -n 19 taskset -c "$1" oracle/tools/build_variant.sh "$2" > "$3/logs/build.$2.log" 2>&1' _ "$POOL" {} "$G" \
    || BUILD_OK=0
fi
# every executable still matches its attested fingerprint
for v in serial inst mutant mutsrc q2poison q3poison q1one q1zero audit; do
  [[ -x oracle/build/$v/swan.exe && "$(sha256sum "oracle/build/$v/swan.exe" | cut -d' ' -f1)" == "$(sed -n 's/^exe_sha256: //p' "oracle/build/$v.fingerprint")" ]] || BUILD_OK=0
done
if [[ $BUILD_OK == 1 ]]; then "$PY" tests/m1b_fixtures/gate.py --write-builds "$G/builds.ok"; else rm -f -- "${SWG_DATA:?}/m1b-fixtures/gate/builds.ok"; fi

# ---- 3-7: per-case generate -> check -> delete (tests/m1b_fixtures/gate.py), then 9 (tamper), then the summary
GARGS=(--root "$G" --cpus "$SWG_CPUS"); [[ $RESUME == 1 ]] && GARGS+=(--resume); [[ $KEEP == 1 ]] && GARGS+=(--keep)
"$PY" tests/m1b_fixtures/gate.py "${GARGS[@]}" 2>&1 | tee "$G/logs/gate_cases.log"
rmdir -- "$G/runs" 2>/dev/null || true
hyg() { DISK_RC=0; bash scripts/agent/disk_check.sh > "$G/logs/disk_check.log" 2>&1 || DISK_RC=$?; LANE_MB="$(du -sm "${SWG_DATA:?}/m1b-fixtures" | cut -f1)"; }
hyg
SARGS=(--commit "$COMMIT" --dirty "$DIRTY" --patch-clean "$PATCH_CLEAN" --disk-rc "$DISK_RC" --lane-mb "$LANE_MB")
"$PY" tests/m1b_fixtures/tamper.py --root "$G" "${SARGS[@]}" --wall "$(( $(date +%s) - T0 ))" 2>&1 | tee "$G/logs/tamper.log" || true
hyg
"$PY" tests/m1b_fixtures/gate_summary.py --root "$G" --out "$G/gate.json" --commit "$COMMIT" --dirty "$DIRTY" \
  --patch-clean "$PATCH_CLEAN" --disk-rc "$DISK_RC" --lane-mb "$LANE_MB" --wall "$(( $(date +%s) - T0 ))"
