#!/usr/bin/env bash
# Schedule proof against the ACCESS AUDIT of the serial oracle (design §4.1; rule "serial read
# versions"): run the audit variant of the oracle on a transport deck, reduce the access log to the
# per-sweep conflict files (tools/audit/conflicts.py) and check the level schedule the port uses
# (sched::levels_structured, the schedule src/point/tcase.cpp build_tables installs) against every
# file with swg-replay --check-conflicts on the capsule of the same deck.
#
#   audit_sched.sh <case> <capsule> <workdir> <swg-replay> [--one-step]
#
# --one-step: nonstationary deck — the audit reducer labels records by (iteration, sweep) only, so two
#   time steps would be merged; the STAGED copy of the deck is cut to its first time step (the
#   committed deck is not touched; the edit is asserted). Access structure per step is the same code.
# Where conflicts.py exports a '.quirks.txt' variant (flow edges of the dead state M_WCAP ACTOT, oracle
# quirk Q2, omitted) that file is the one checked: manager decision L0021 — Q2 is task-local in the
# port (the transport kernel has no such state at all).
# Prints "AUDIT <case> files=<n> ok=<n> edges=<sum> war_edges=<n>"; exit 0 only if every file passes.
set -euo pipefail
export LC_ALL=C
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
source "$ROOT/scripts/host.sh"   # $SWG_CPUS, python3 + numpy of the toolchain
[[ $# -ge 4 ]] || { sed -n 2,16p "$0" >&2; exit 2; }
CASE="$1"; CAPS="$2"; W="$3"; REPLAY="$4"; ONE="${5:-}"
PY="${SWG_PY:-python3}"
EXE="$ROOT/oracle/build/audit/swan.exe"
[[ -x "$EXE" ]] || { echo "[audit_sched] build the audit oracle first (oracle/tools/build_variant.sh audit)" >&2; exit 2; }
[[ ! -e "$W" ]] || { echo "[audit_sched] $W exists; give a fresh directory" >&2; exit 2; }
mkdir -p "$W"
RUN="$W/run"
"$PY" "$ROOT/oracle/tools/caseman.py" stage "$CASE" "$RUN"
if [[ "$ONE" == "--one-step" ]]; then
  grep -q '^COMPUTE NONSTAT 20000101.000000 10 MIN 20000101.002000$' "$RUN/INPUT"
  sed -i 's/^COMPUTE NONSTAT 20000101.000000 10 MIN 20000101.002000$/COMPUTE NONSTAT 20000101.000000 10 MIN 20000101.001000/' "$RUN/INPUT"
  grep -q '^COMPUTE NONSTAT 20000101.000000 10 MIN 20000101.001000$' "$RUN/INPUT"
fi
CPUS="$SWG_CPUS"
( cd "$RUN" && ulimit -c 0 && SWG_AUDIT=1 SWG_AUDIT_ITERS=1:2 timeout 900 nice -n 19 taskset -c "$CPUS" "$EXE" > console.log 2>&1 )
[[ -f "$RUN/norm_end" ]] || { echo "[audit_sched] audit run of $CASE did not end normally" >&2; exit 1; }
timeout 1800 nice -n 19 taskset -c "$CPUS" "$PY" "$ROOT/tools/audit/conflicts.py" "$RUN" --exe "$EXE" --case "$CASE" \
  --out "$W/conflicts.json" --report "$W/report.txt" --export-dir "$W/export" > "$W/conflicts.log" 2>&1
n=0; ok=0; edges=0; war=0
: > "$W/check.log"
for f in "$W"/export/conflicts.iter*.sweep?.txt; do
  case "$f" in *.quirks.txt) continue;; esac
  q="${f%.txt}.quirks.txt"; [[ -f "$q" ]] && f="$q"
  n=$((n + 1))
  out="$(timeout 300 nice -n 19 taskset -c "$CPUS" "$REPLAY" --check-conflicts "$CAPS" --conflicts "$f" 2>&1 || true)"
  echo "$(basename "$f"): $out" >> "$W/check.log"
  if [[ "$out" == "CONFLICT CHECK OK"* ]]; then
    ok=$((ok + 1))
    e="$(sed -n 's/^CONFLICT CHECK OK sweep [0-9]*: \([0-9]*\) edges.*/\1/p' <<< "$out")"; edges=$((edges + e))
  fi
  w="$(awk '$1 == "edge" && $4 ~ /^WAR/' "$f" | wc -l)"; war=$((war + w))
done
# the access log is large and reproducible: remove it by exact path
rm -f "$RUN/swg_audit.acc" "$RUN/swg_audit.heap" "$RUN/swg_audit.seg"
echo "AUDIT $CASE files=$n ok=$ok edges=$edges war_edges=$war"
[[ $n -gt 0 && $ok -eq $n ]]
