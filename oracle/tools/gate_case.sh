#!/usr/bin/env bash
# One suite case of the m0-oracle gate: generate -> check -> delete (called by scripts/gate_m0_oracle.sh, one core).
#   SWG_GATE_DIR=<gate run dir> SWG_CPUS=<one core> SWG_GATE_KEEP=0|1 oracle/tools/gate_case.sh <case>
# Every sub-step is logged to <gate dir>/logs/case.<case>.log and recorded as "<step> <rc> <seconds>" in
# <gate dir>/cases/<case>.tsv.  The case starts fresh (gate_clean.py --case --fresh).  The regenerable bulk of the
# case (run directories, savepoint dumps, audit logs and exports) is removed by gate_clean.py --case twice: after the
# twin comparison (before the canary and audit runs) and at the end, each time only if every sub-step so far returned
# 0; the small proof JSONs and run.json stay.  A case with a failed sub-step keeps its scratch for diagnosis.
# The last line of the tsv, `case_done`, records the case exit status (`0` = all sub-steps passed, `1` = at least one
# sub-step failed): the gate's --resume keeps only cases with `case_done` rc=0 and every sub-step rc=0, and reruns
# failed or incomplete cases from scratch.
set -uo pipefail
export LC_ALL=C
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
c="$1"
CORE="${SWG_CPUS:?}"      # the ONE CPU of this case (set by the gate; host.sh keeps a value that is set)
source "$ROOT/scripts/host.sh"
G="${SWG_GATE_DIR:?}"; PY="${SWG_PY:-python3}"; KEEP="${SWG_GATE_KEEP:-0}"
export SWG_CORES="$CORE" SWG_CPUS="$CORE" SWG_PY="$PY"
export SWG_RUN_ROOT="$G/runs" SWG_PARITY_OUT="$G/parity" SWG_TWIN_ROOT="$G/runs/twin"
LOG="$G/logs/case.$c.log"; TSV="$G/cases/$c.tsv"
: > "$LOG"; : > "$TSV"
FAILED=0; PAUSED=0
VISIT=" haringvliet01 canairy_parent ring f32harin shoal02 "
CREADER=" shoal01 f32harin haringvliet01 "
Q1CASES=" refrac slancur shoal01 shoal02 shoal03 shoal04 ring "       # the ISURF = 0 cases
declare -A AUDIT_ITERS=([haringvliet01]=1:3 [canairy_parent]=1:2 [refrac]=1:2)

sub() {  # sub <name> <command…>
  local name="$1"; shift
  local t0; t0=$(date +%s)
  echo "=== $name: $*" >> "$LOG"
  "$@" >> "$LOG" 2>&1; local rc=$?
  printf '%s\t%s\t%s\n' "$name" "$rc" "$(( $(date +%s) - t0 ))" >> "$TSV"
  [[ $rc -eq 0 ]] || FAILED=1
  [[ $rc -eq 75 ]] && PAUSED=1          # scripts/host.sh refused to load: owner pause
  return $rc
}
pin() { nice -n 19 taskset -c "$CORE" "$@"; }
mutant() {   # the deliberately bad savepoint must make the proof FAIL
  "$PY" oracle/tools/parity.py refrac --variant mutant --no-determinism --out "$G/parity/mutant/refrac.json"
  [[ $? -ne 0 ]] && grep -q '"verdict": "FAIL"' "$G/parity/mutant/refrac.json"
}
canary() {
  SWG_RUN_ROOT="$G/runs/canary" scripts/run_case.sh "$c" q1one && SWG_RUN_ROOT="$G/runs/canary" scripts/run_case.sh "$c" q1zero
}
conflicts() {   # the report goes to its file; stdout would be megabytes
  pin "$PY" tools/audit/conflicts.py "$G/runs/audit/$c-audit" --exe oracle/build/audit/swan.exe --case "$c" \
      --out "$G/audit/$c.conflicts.json" --report "$G/audit/$c.report.txt" --export-dir "$G/audit/$c" > /dev/null
}
prune() {   # prune <step name>: remove the bulk of the case made so far, unless a sub-step failed or --keep
  [[ $FAILED -eq 0 && "$KEEP" == 0 ]] && sub "$1" "$PY" oracle/tools/gate_clean.py "$G" --case "$c"
  return 0
}
twinreport() {
  ( cd tools && pin "$PY" -m swgcmp twin --serial-root "$G/runs" --state-root "$PAR" --twin-root "$G/runs/twin" --cases "$c" \
      --out "$G/twin/parts/$c.json" )
}

sub fresh "$PY" oracle/tools/gate_clean.py "$G" --case "$c" --fresh      # leftovers of an earlier attempt in this directory
sub serial scripts/run_case.sh "$c" serial
sub excmask pin "$PY" oracle/tools/mkexcmask.py --root "$G/runs" --check --out "$G/excmask/$c.json" "$c"
sub parity "$PY" oracle/tools/parity.py "$c" --variant inst --out "$G/parity/$c.json"
PAR="$(ls -d "$G"/runs/parity-inst-* 2>/dev/null | head -1)"; PAR="${PAR:-$G/runs/parity-inst-missing}"
[[ "$c" == refrac ]] && sub mutant mutant
[[ "$c" == haringvliet01 ]] && sub negatives pin "$PY" tests/oracle/check_parity_negatives.py "$c" --root "$G/runs" --out "$G/parity/mutant/negatives.json"
[[ "$VISIT" == *" $c "* ]] && sub visit pin "$PY" tests/oracle/check_visit.py "$PAR/$c-on/sp.swgsp" --out "$G/visit/$c.json"
[[ "$CREADER" == *" $c "* ]] && sub creader pin "$PY" tests/oracle/c_reader_check.py "$PAR/$c-on/sp.swgsp" --workdir "$G/creader/work-$c" --out "$G/creader/$c.json"
sub twinruns oracle/tools/twin_suite.sh "$c"
sub twin twinreport
prune prune1     # serial, parity and twin runs are not read again: canary and audit start on an empty case
[[ "$Q1CASES" == *" $c "* ]] && sub canary canary
if [[ -n "${AUDIT_ITERS[$c]:-}" ]]; then
  sub audit env SWG_AUDIT=1 SWG_AUDIT_ITERS="${AUDIT_ITERS[$c]}" SWG_RUN_ROOT="$G/runs/audit" scripts/run_case.sh "$c" audit
  sub conflicts conflicts
fi
prune prune
# owner pause (AGENTS.md section 3): an interrupted case is not finished - no end mark, --resume runs it again
if [[ $PAUSED -eq 1 || -e "$SWG_DATA/PAUSE" ]]; then echo "[gate] case $c interrupted by the owner pause (not marked as done)"; exit 75; fi
printf 'case_done\t%d\t0\n' "$FAILED" >> "$TSV"
echo "[gate] case $c $([[ $FAILED -eq 0 ]] && echo ok || echo FAILED: scratch kept) ($(awk -F'\t' '{s+=$3} END {print s+0}' "$TSV") s)"
exit $FAILED
