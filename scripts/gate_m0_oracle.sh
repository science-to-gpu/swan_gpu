#!/usr/bin/env bash
# Gate of lane m0-oracle (dev-record).  Everything is rebuilt and rerun; nothing in the tree is written.
#
#   scripts/gate_m0_oracle.sh [--keep] [--resume]   -> $SWG_GATE_ROOT/<commit>/gate.json, copied to <parent of $SWG_GATE_ROOT>/gate.json
#                                           (default: $SWG_DATA/m0-oracle/gate.json)
# Host settings (data directory, CPUs, toolchain) come from scripts/host.sh.
#
# The suite is processed CASE BY CASE, one case per CPU (oracle/tools/gate_case.sh): generate -> check -> delete.
# DISK (project rule: total <= 20 GiB also while a gate runs): a case is started only while the ESTIMATED scratch of
# all running cases (oracle/tools/caseman.py scratch: from grid size and iteration count) stays within
# SWG_GATE_SCRATCH_MIB (default 13312); a CPU stays idle rather than exceed it, so the big cases (Canairy parent,
# Canairy nest, ring) never hold their scratch together.  The order of starts is longest case first among those that
# fit.  Target for the measured peak: SWG_GATE_PEAK_TARGET_MIB (default 15360 = 15 GiB); peak, target, estimates and
# the schedule are reported in gate.json (extra) - the scheduling changes when a check runs, never what it checks.
# The regenerable bulk of a case (run directories, savepoint dumps, audit logs and exports) is removed by
# oracle/tools/gate_clean.py --case as soon as its checks returned 0 (after the twin comparison and again at the end
# of the case); run.json, proof JSONs, reports and logs stay.  After the
# verdict the rest of the scratch is removed when the gate PASSED.  A failed case keeps its scratch for diagnosis
# (remove it afterwards with oracle/tools/gate_clean.py <run dir>).  --keep (or SWG_GATE_KEEP=1) keeps everything.
# The peak size of the run directory is sampled and reported in gate.json (extra.disk_peak_mb).
#
# --resume (owner pause rule, AGENTS.md section 3): continue an interrupted gate of the SAME commit in the same run
# directory.  Case retention and steps.tsv validation use the single authoritative validator in
# oracle/tools/gate_summary.py (--resume-plan / --check-case-tsv): a case is kept ONLY if its cases/<case>.tsv passes
# strict validation (all applicable required sub-steps present with rc=0 and valid durations, exactly one well-formed
# `case_done` rc=0 as the very last non-empty line, and no unresolved aggregate failure in steps.tsv); every failed,
# incomplete, or invalidated case starts fresh.  The builds are kept only if steps.tsv is well-formed with build rc=0
# and every executable still has the sha256 of its fingerprint.  Without --resume
# everything is rebuilt and rerun.  While the owner's pause flag exists (scripts/host.sh refuses to load, exit 75)
# nothing starts; a case interrupted by a pause is never marked as done.  Every invocation is listed in gate.json
# (extra.invocations).
#
#   SWG_GATE_ROOT   default $SWG_DATA/m0-oracle/gate               (run directory = $SWG_GATE_ROOT/<commit12>[-dirty])
#   SWG_GATE_STEPS  default "build cases selftest gateselftest twinreport summary"
#   SWG_GATE_CASES  default: all suite cases (a subset is for debugging: the summary then FAILS on the missing cases)
#   SWG_CORES       default: the CPUs of $SWG_CPUS (scripts/host.sh), one case per CPU, nice 19
#   SWG_GATE_SCRATCH_MIB / SWG_GATE_PEAK_TARGET_MIB   admission budget (estimated) and target of the measured disk peak
#   SWG_EXTERNAL    directory to link as external/ when the checkout has none (else scripts/fetch_swan.sh is used)
#
# Pass (pre-registered): all suite cases run on `serial` with recorded fingerprints; parity PASS on all cases, savepoints
# off and on, record counts > 0; the deliberate bad savepoint is caught; visitation export == independently rebuilt loop
# order on structured cases and == fptr/flist on f32harin; conflict sets for haringvliet01 and canairy_parent with every
# entry classified; swgcmp self-test (identical PASS, every mutant FAIL); twin report present.
# Wall time about one hour on four cores.
set -uo pipefail
export LC_ALL=C
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
source "$ROOT/scripts/host.sh"   # $SWG_DATA, $SWG_CPUS, toolchain (gfortran, gcc, python3 + numpy) on PATH
KEEP="${SWG_GATE_KEEP:-0}"; RESUME=0
for a in "$@"; do
  case "$a" in
    --keep) KEEP=1 ;;
    --resume) RESUME=1 ;;
    -h|--help) sed -n '2,40p' "$0"; exit 0 ;;
    *) echo "[gate] unknown argument: $a (only --keep, --resume)" >&2; exit 2 ;;
  esac
done
PY="${SWG_PY:-python3}"
for t in gfortran gcc perl make taskset timeout "$PY"; do
  command -v "$t" >/dev/null 2>&1 || { echo "[gate] $t not on PATH (toolchain: scripts/host.sh, \$SWG_ENV)" >&2; exit 2; }
done
# lane tools may import only what the toolchain of scripts/host.sh provides (rule L0049): checked before anything runs
"$PY" oracle/tools/check_imports.py --selftest > /dev/null || { "$PY" oracle/tools/check_imports.py >&2; echo "[gate] import check failed: nothing started" >&2; exit 2; }
# another project is timing (swg-gpu skill): start no CPU- or disk-heavy job
QUIET="${SWG_QUIET_FLAG:-/tmp/swan_gpu_quiet}"
[[ -e "$QUIET" ]] && { echo "[gate] $QUIET exists: no heavy job now" >&2; exit 3; }
COMMIT="$(git rev-parse --short=12 HEAD)"
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || COMMIT="$COMMIT-dirty"
GROOT="${SWG_GATE_ROOT:-$SWG_DATA/m0-oracle/gate}"
G="$GROOT/$COMMIT"
STEPS="${SWG_GATE_STEPS:-build cases selftest gateselftest twinreport summary}"
BUDGET="${SWG_GATE_SCRATCH_MIB:-13312}"; TARGET="${SWG_GATE_PEAK_TARGET_MIB:-15360}"
export SWG_CORES="${SWG_CORES:-${SWG_CPUS//,/ }}"
read -r -a CORES <<< "$SWG_CORES"
POOL="$(IFS=,; echo "${CORES[*]}")"
if [[ $RESUME == 1 && ! -f "$G/steps.tsv" ]]; then echo "[gate] --resume: no interrupted gate of commit $COMMIT under $G" >&2; exit 2; fi
mkdir -p "$G/logs" "$G/runs" "$G/parity/mutant" "$G/visit" "$G/creader" "$G/audit" "$G/twin/parts" "$G/cases" "$G/excmask"
realpath "$G" > "$G/.swg_gate_dir"      # marker: the only directories gate_clean.py will touch
export SWG_PY="$PY"
if [[ -n "${SWG_GATE_CASES:-}" ]]; then
  read -r -a CASES <<< "$SWG_GATE_CASES"
else   # longest cases first, so that no core is left with the big ones at the end
  mapfile -t CASES < <("$PY" -c 'import sys; sys.path.insert(0, "oracle/tools"); import caseman
print("\n".join(sorted(caseman.cases(), key=lambda c: -caseman.manifest(c)["reference"]["wall_s"])))')
fi
VARIANTS=(serial inst ref64 ref0 mutant audit o0 o0i fma fmai inst64 q1one q1zero)
case_passed() {   # single authoritative validator shared with oracle/tools/gate_summary.py
  "$PY" oracle/tools/gate_summary.py --check-case-tsv "$G" "$1"
}
builds_intact() {   # steps.tsv had well-formed build rc=0 (checked by gate_summary.py) and every executable matches its fingerprint
  [[ "${BUILD_STEPS_OK:-0}" == 1 ]] || return 1
  local v
  for v in "${VARIANTS[@]}"; do
    [[ -x oracle/build/$v/swan.exe && -f oracle/build/$v.fingerprint ]] || return 1
    [[ "$(sha256sum "oracle/build/$v/swan.exe" | cut -d' ' -f1)" == "$(sed -n 's/^exe_sha256: //p' "oracle/build/$v.fingerprint")" ]] || return 1
  done
}
KEPT=(); TODO=("${CASES[@]}"); SKIP_BUILD=0; BUILD_STEPS_OK=0; BUILD_SEC=""
if [[ $RESUME == 1 ]]; then
  PLAN_JSON="$G/logs/resume_plan.json"
  "$PY" oracle/tools/gate_summary.py --resume-plan "$G" --apply --out "$PLAN_JSON" --cases "${CASES[@]}" || {
    echo "[gate] --resume: failed to compute resume plan" >&2; exit 2
  }
  mapfile -t KEPT < <("$PY" -c 'import json,sys; d=json.load(open(sys.argv[1]))["kept"]; sys.stdout.write("\n".join(d)+("\n" if d else ""))' "$PLAN_JSON")
  mapfile -t TODO < <("$PY" -c 'import json,sys; d=json.load(open(sys.argv[1]))["todo"]; sys.stdout.write("\n".join(d)+("\n" if d else ""))' "$PLAN_JSON")
  BUILD_STEPS_OK="$("$PY" -c 'import json,sys; print(1 if json.load(open(sys.argv[1]))["build_steps_ok"] else 0)' "$PLAN_JSON")"
  BUILD_SEC="$("$PY" -c 'import json,sys; s=json.load(open(sys.argv[1]))["build_seconds"]; print("" if s is None else s)' "$PLAN_JSON")"
  "$PY" -c 'import json,sys
p = json.load(open(sys.argv[1]))
for note in p.get("step_invalidation_notes", []):
    print(f"[gate] --resume: {note}")
for c, reasons in sorted(p.get("rejected_cases", {}).items()):
    print(f"[gate] --resume: rejecting case {c}: {reasons}")' "$PLAN_JSON"
  builds_intact && SKIP_BUILD=1
  if [[ $SKIP_BUILD == 1 ]]; then
    printf 'build\t0\t%s\n' "$BUILD_SEC" > "$G/steps.tsv"
  else
    : > "$G/steps.tsv"
  fi
  echo "[gate] --resume: ${#KEPT[@]} passed case(s) kept (${KEPT[*]:-none}), ${#TODO[@]} to run, builds $([[ $SKIP_BUILD == 1 ]] && echo kept || echo redone)"
else
  : > "$G/steps.tsv"; : > "$G/logs/disk_mb.log"; : > "$G/logs/rss_kb.log"; : > "$G/invocations.tsv"; : > "$G/schedule.tsv"
  rm -f "$G"/cases/*.tsv
fi
printf '%s\t%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$([[ $RESUME == 1 ]] && echo resume || echo start)" "${KEPT[*]:-}" "${TODO[*]:-}" >> "$G/invocations.tsv"
printf '{"budget_mib": %s, "peak_target_mib": %s, "cpus": "%s"}\n' "$BUDGET" "$TARGET" "${CORES[*]}" > "$G/schedule.json"
printf '%s\tinvocation\t-\t-\t0\t0\n' "$(date +%s)" >> "$G/schedule.tsv"      # nothing of an interrupted invocation runs any more
"$PY" oracle/tools/check_imports.py --out "$G/imports.json" > "$G/logs/imports.log" 2>&1 || { cat "$G/logs/imports.log" >&2; exit 2; }
Q1CASES=(refrac slancur shoal01 shoal02 shoal03 shoal04 ring)     # the ISURF = 0 cases

step() {  # step <name> <command…>: run, log, record the exit code; a failed step never stops the gate
  local name="$1"; shift
  local t0; t0=$(date +%s)
  echo "[gate] $name …"
  "$@" > "$G/logs/$name.log" 2>&1; local rc=$?
  printf '%s\t%s\t%s\n' "$name" "$rc" "$(( $(date +%s) - t0 ))" >> "$G/steps.tsv"
  echo "[gate] $name rc=$rc ($(( $(date +%s) - t0 )) s)"
}
want() { [[ " $STEPS " == *" $1 "* ]] && ! { [[ "$1" == build ]] && [[ $SKIP_BUILD == 1 ]]; }; }

if [[ ! -e external ]]; then
  if [[ -n "${SWG_EXTERNAL:-}" ]]; then ln -s "$SWG_EXTERNAL" external; else scripts/fetch_swan.sh > "$G/logs/fetch.log" 2>&1; fi
fi
# every 20 s while this script lives: size of the run directory and resident memory of the largest process of this
# gate (session of the script); the peaks go into gate.json
GATE_PID=$$; GATE_SID="$(ps -o sid= -p $$ | tr -d ' ')"
( trap 'kill "${spid:-}" 2>/dev/null || true; exit 0' TERM
  while kill -0 "$GATE_PID" 2>/dev/null; do
    du -sm "$G" 2>/dev/null | cut -f1 >> "$G/logs/disk_mb.log"
    ps -eo sid=,rss=,comm= | awk -v s="$GATE_SID" '$1 == s && $3 != "ps" && $2 > m { m = $2 } END { print m + 0 }' >> "$G/logs/rss_kb.log"
    sleep 20 & spid=$!; wait $spid 2>/dev/null || true
  done ) < /dev/null > /dev/null 2>&1 &
MON_PID=$!
trap 'kill "$MON_PID" 2>/dev/null || true' EXIT

do_build() {
  local rc=0
  printf '%s\n' serial inst ref64 ref0 | xargs -P "${#CORES[@]}" -I{} nice -n 19 taskset -c "$POOL" scripts/build_oracle.sh {} || rc=1
  printf '%s\n' mutant audit o0 o0i fma fmai inst64 q1one q1zero | xargs -P "${#CORES[@]}" -I{} nice -n 19 taskset -c "$POOL" oracle/tools/build_variant.sh {} || rc=1
  for v in "${VARIANTS[@]}"; do
    [[ -x oracle/build/$v/swan.exe && -f oracle/build/$v.fingerprint ]] || { echo "missing variant $v"; rc=1; }
  done
  return $rc
}
do_cases() {   # one case per core: serial, exception masks, parity (+ mutant, negatives), visit, C reader, twins, canary, audit, prune
  export SWG_GATE_DIR="$G" SWG_GATE_KEEP="$KEEP"
  local rc=0 c w cpu pid i started crc
  # admission: one case per free CPU, started only while the estimated scratch of the running cases stays within the
  # budget (a case that alone exceeds it runs alone); first case in the list (longest first) that fits
  local -A W=() CPU_OF=() CASE_OF=()
  while read -r c w; do W[$c]=$w; done < <("$PY" oracle/tools/caseman.py scratch "${CASES[@]}")
  local pending=("${TODO[@]}") free=("${CORES[@]}") used=0
  while [[ ${#pending[@]} -gt 0 || ${#CASE_OF[@]} -gt 0 ]]; do
    started=0
    if [[ ${#free[@]} -gt 0 && ${#pending[@]} -gt 0 && ! -e "$SWG_DATA/PAUSE" ]]; then
      for i in "${!pending[@]}"; do
        c="${pending[$i]}"
        if [[ ${#CASE_OF[@]} -eq 0 || $(( used + ${W[$c]} )) -le $BUDGET ]]; then
          cpu="${free[0]}"; free=("${free[@]:1}")
          SWG_CPUS="$cpu" oracle/tools/gate_case.sh "$c" &
          pid=$!; CPU_OF[$pid]="$cpu"; CASE_OF[$pid]="$c"; used=$(( used + ${W[$c]} ))
          printf '%s\tstart\t%s\t%s\t%s\t%s\n' "$(date +%s)" "$c" "$cpu" "${W[$c]}" "$used" >> "$G/schedule.tsv"
          unset 'pending[i]'; pending=("${pending[@]}"); started=1
          break
        fi
      done
    fi
    [[ $started -eq 1 ]] && continue
    [[ ${#CASE_OF[@]} -gt 0 ]] || break                    # owner pause and nothing running: the rest stays for --resume
    wait -n -p pid "${!CASE_OF[@]}"; crc=$?
    [[ -n "${pid:-}" && -n "${CASE_OF[$pid]:-}" ]] || { echo "[gate] scheduler lost track of its cases"; rc=1; break; }
    [[ $crc -eq 0 ]] || rc=1
    c="${CASE_OF[$pid]}"; free+=("${CPU_OF[$pid]}"); used=$(( used - ${W[$c]} ))
    printf '%s\tend\t%s\t%s\t%s\t%s\n' "$(date +%s)" "$c" "${CPU_OF[$pid]}" "${W[$c]}" "$used" >> "$G/schedule.tsv"
    unset "CASE_OF[$pid]" "CPU_OF[$pid]"
  done
  # every case must have finished cleanly (authoritative validator shared with gate_summary.py)
  local c
  for c in "${CASES[@]}"; do
    case_passed "$c" || { echo "[gate] case $c did not finish cleanly (failed strict TSV validation)"; rc=1; }
  done
  # the sub-steps of all cases as gate steps: worst exit code, summed seconds
  if compgen -G "$G/cases/*.tsv" > /dev/null; then
    awk -F'\t' '{ if (!($1 in rc) || $2 > rc[$1]) rc[$1] = $2; s[$1] += $3 } END { for (k in rc) printf "%s\t%s\t%s\n", k, rc[k], s[k] }' \
      "$G"/cases/*.tsv | sort >> "$G/steps.tsv"
  fi
  return $rc
}
do_selftest() { ( cd tools && "$PY" -m swgcmp selftest --out "$G/swgcmp_selftest.json" ); }
do_gateselftest() {
  if [[ "${SWG_IN_GATE_SELFTEST:-0}" == 1 ]]; then
    echo "[gate] recursion guard: refusing nested gateselftest (SWG_IN_GATE_SELFTEST=1)" >&2
    return 2
  fi
  SWG_IN_GATE_SELFTEST=1 nice -n 19 taskset -c "$POOL" "$PY" tests/oracle/check_gate_summary.py --out "$G/gate_selftest.json"
}
do_twinreport() {   # per-case measurements (twin/parts) -> report, slim summary, PROPOSED tolerance files
  ( cd tools && nice -n 19 taskset -c "$POOL" "$PY" -m swgcmp twin --serial-root "$G/runs" --state-root "$G/runs" --twin-root "$G/runs/twin" \
      --from-report "$G/twin/parts" --out "$G/twin/twin_report.full.json" --summary "$G/twin/twin_report.json" --propose "$G/twin" )
}

for s in build cases selftest gateselftest twinreport; do
  want "$s" && step "$s" "do_$s"
done
if want summary; then
  "$PY" oracle/tools/gate_summary.py "$G" "$COMMIT" "${Q1CASES[@]}" | tee "$G/logs/summary.log"
  rc=${PIPESTATUS[0]}
  verdict="$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("verdict",""))' "$G/gate.json" 2>/dev/null || true)"
  [[ -f "$G/gate.json" ]] && cp "$G/gate.json" "$(dirname "$GROOT")/gate.json"
  if [[ $rc -eq 0 && "$verdict" != "PASS" ]]; then
    echo "[gate] summary exited 0 but gate.json verdict is '$verdict' (expected PASS): failing closed" >&2
    rc=1
  fi
  if [[ "$KEEP" != 0 ]]; then
    echo "[gate] --keep: scratch kept under $G ($(du -sh "$G" | cut -f1))"
  elif [[ $rc -ne 0 || "$verdict" != "PASS" ]]; then
    echo "[gate] not PASS: scratch of the failed cases kept for diagnosis under $G ($(du -sh "$G" | cut -f1));" \
         "remove it afterwards: oracle/tools/gate_clean.py $G"
  else
    "$PY" oracle/tools/gate_clean.py "$G" 2>&1 | tee "$G/logs/clean.log"
    [[ ${PIPESTATUS[0]} -eq 0 ]] || echo "[gate] cleaning failed; verdict unchanged, scratch left under $G" >&2
    echo "[gate] run directory after cleaning: $(du -sh "$G" | cut -f1)"
  fi
  exit "$rc"
fi
