#!/usr/bin/env bash
# Gate of lane m1b-tolerances (dev-record): hardened comparator swgcmp-2 + PROPOSED F1 tolerance
# tables (schema swg-tolerance-2) + F2 denominator census.  CPU only: this script starts NO GPU command.
#
#   scripts/gate_m1b_tolerances.sh [--keep] [--resume]
#       -> $SWG_GATE_ROOT/<commit12>[-dirty]/gate.json, copied to $SWG_DATA/m1b-tolerances/gate.json
#
# Host settings come from scripts/host.sh; the lane's CPUs are SWG_CPUS (default 2,8; a given set is kept, e.g.
# SWG_CPUS=2,3,8,9), nice 19, taskset, every job under timeout.  The two runs of a pair get one CPU each, or with four
# or more CPUs the first and second half zipped (2,3,8,9 -> 2,8 and 3,9: SMT siblings).  Nothing in the tree is written.
#
# Pass (pre-registered, dev-record + docs/consortium/tolerances_review_astra.md):
#   imports      the tools import only what the toolchain provides (oracle/tools/check_imports.py)
#   quantities   tools/swgcmp/quantities_data.py == the output registry of the pinned SWAN 41.51 source
#   tables       the three PROPOSED tables and the ratification manifest are exactly what tools/swgcmp/mktables.py
#                writes from the calibration evidence and the frozen fixtures; valid swg-tolerance-2; status PROPOSED
#   selftest     full swgcmp self-test PASS: identical inputs pass, EVERY mutant fails for the stated reason, and the
#                named mutants of the reviews are all killed (unknown metric key, MAT fill + QB = 1.0001, two-lobe
#                redistribution, zeroed JDHS, zeroed JDTM, one-bin RTpeak shift, ring hot.AC2 exposure; review
#                2026-12-06: zeroed 1.9e-6 JDHS / 1.4e-6 JDTM mesh updates, candidate formats 0.E+01 / 4E+02, stale
#                peak indices, last-bin finite TPS, case-label override, QC 2 spelling, negative Hsig under the
#                diagnostic, windowed DIR, --only DIR without candidate Hsig, unregistered fragment, second hotfile,
#                restart time, VTS closing tag, duplicated SPECOUT location, 2^53 integers, replay parity attestation,
#                NPART unit, INRHOG Ssurf unit; review pass 2: tie shift IDIRM 1->6 with stale PkDir, tie shift ISIGM
#                6->12 at the last bin with finite TPsmoo, identical ASCII RTpeak 8.1401 under a sub-quantum limit, a
#                1-record solve.scalars savepoint of a non-pinned variant under all three tables, successive QUANTITY
#                clauses, --only Dir with a moved co-located Dist, a surplus SPECOUT token, an outer serial exe of 64
#                zeros; sync round: every peak-ambiguous failure listed with location); fail-first evidence:
#                tests/tolerances/failfirst_79e647f.json, failfirst_e2dae60.json, failfirst_d2b26e7.json
#   f2census     tests/tolerances/f2_denominator.yaml: totals, unique rows, cited source lines, full parser keyword
#                coverage (and features.yaml of lane/m1a-transport as a subset when that branch is reachable)
#   build        serial, inst, o0, o0i, fma, fmai oracles built; serial exe == pin (cmake/oracle_pin.txt)
#   cases        every calibration and held-out case (14): six runs end normally; the frozen fixture registration
#                (effective options, field manifest, Hmin_m) is reproduced exactly from the regenerated serial oracle;
#                both twin pairs are replayed through the actual judge under the three tables
#   replay       28 pairs replayed, every failed field listed with reasons and location; both parity attestations and
#                the run / judge / table identities of every pair hold (else no report is merged); savepoints neutral; the
#                registered expectations hold (pairs that were bit-identical in m0-oracle pass every table; ring is a
#                strict diagnostic under every table; ring/fma's delivered hot.AC2 exceedance 0.0002404 is listed);
#                the report in git (tests/tolerances/replay_report.json) is reproduced
# A twin pair that FAILS a table does not fail the gate: the replay is evidence for the review of PROPOSED rows and
# of exact defaults, and every such failure is listed in the report (never a reason to change a number afterwards).
#
# DISK (lane directory <= 5 GiB): one case at a time, generate -> check -> delete: serial + inst, then per twin the
# pristine and the savepoint run, replay, delete the twin's runs by exact path; at the end of a case its run
# directories are removed.  Only gate.json, the per-case JSONs, the replay report and logs stay.  --keep keeps a
# failed or finished case's runs.  The peak of the gate directory is sampled and reported.
# --resume (owner pause rule): continue an interrupted gate of the SAME commit: builds are kept when every executable
# still matches its fingerprint, cases with cases/<case>.done are kept, everything else is redone.  While the pause
# flag exists scripts/host.sh refuses to load and nothing starts; a case interrupted by a pause is never marked done.
#
#   SWG_GATE_ROOT   default $SWG_DATA/m1b-tolerances/gate
#   SWG_GATE_CASES  default: all 14 (a subset is for debugging: the gate then FAILS on the missing cases)
#   SWG_EXTERNAL    directory to link as external/ when the checkout has none (else scripts/fetch_swan.sh)
# Wall time about 50 minutes on two cores.
set -uo pipefail
export LC_ALL=C
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export SWG_CPUS="${SWG_CPUS:-2,8}"               # the lane's CPU set (contract); host.sh keeps a set that is given
export SWG_CPUS_TIMING="${SWG_CPUS_TIMING:-${SWG_CPUS%%,*}}"
source "$ROOT/scripts/host.sh"                   # $SWG_DATA, toolchain (gfortran, python3 + numpy); exits while paused
KEEP="${SWG_GATE_KEEP:-0}"; RESUME=0
for a in "$@"; do
  case "$a" in
    --keep) KEEP=1 ;;
    --resume) RESUME=1 ;;
    -h|--help) sed -n '2,54p' "$0"; exit 0 ;;
    *) echo "[gate] unknown argument: $a (only --keep, --resume)" >&2; exit 2 ;;
  esac
done
PY="${SWG_PY:-python3}"; export SWG_PY="$PY"
for t in gfortran gcc perl make taskset timeout sha256sum "$PY"; do
  command -v "$t" >/dev/null 2>&1 || { echo "[gate] $t not on PATH (toolchain: scripts/host.sh, \$SWG_ENV)" >&2; exit 2; }
done
QUIET="${SWG_QUIET_FLAG:-/tmp/swan_gpu_quiet}"
[[ -e "$QUIET" ]] && { echo "[gate] $QUIET exists: no heavy job now" >&2; exit 3; }
COMMIT="$(git rev-parse --short=12 HEAD)"
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || COMMIT="$COMMIT-dirty"
GROOT="${SWG_GATE_ROOT:-$SWG_DATA/m1b-tolerances/gate}"
G="$GROOT/$COMMIT"
IFS=, read -r -a _cpu <<< "$SWG_CPUS"
if (( ${#_cpu[@]} >= 4 )); then _h=$(( ${#_cpu[@]} / 2 )); CORES=("${_cpu[0]},${_cpu[$_h]}" "${_cpu[1]},${_cpu[$((_h + 1))]}")
elif (( ${#_cpu[@]} >= 2 )); then CORES=("${_cpu[0]}" "${_cpu[1]}")
else CORES=("$SWG_CPUS" "$SWG_CPUS"); fi
RUN="nice -n 19 taskset -c $SWG_CPUS"
SWGCMP="$RUN env PYTHONPATH=$ROOT/tools $PY -m swgcmp"
ALL_CASES=(refrac shoal01 shoal02 slancur haringvliet01 haringvliet03 f32harin canairy_parent shoal03 shoal04 ring haringvliet02 haringvliet04 canairy_nest)
if [[ -n "${SWG_GATE_CASES:-}" ]]; then read -r -a CASES <<< "$SWG_GATE_CASES"; else CASES=("${ALL_CASES[@]}"); fi
VARIANTS=(serial inst o0 o0i fma fmai)
if [[ $RESUME == 1 && ! -f "$G/steps.tsv" ]]; then echo "[gate] --resume: no interrupted gate of commit $COMMIT under $G" >&2; exit 2; fi
mkdir -p "$G/logs" "$G/runs" "$G/replay" "$G/cases"
T_START=$(date +%s)
paused() { [[ -e "$SWG_DATA/PAUSE" ]]; }
builds_intact() {
  local v
  for v in "${VARIANTS[@]}"; do
    [[ -x oracle/build/$v/swan.exe && -f oracle/build/$v.fingerprint ]] || return 1
    [[ "$(sha256sum "oracle/build/$v/swan.exe" | cut -d' ' -f1)" == "$(sed -n 's/^exe_sha256: //p' "oracle/build/$v.fingerprint")" ]] || return 1
  done
}
SKIP_BUILD=0
if [[ $RESUME == 1 ]]; then
  grep -q -P '^build\t0\t' "$G/steps.tsv" && builds_intact && SKIP_BUILD=1
  grep -v -P '^(cases|replay|summary)\t' "$G/steps.tsv" > "$G/steps.tsv.new"; mv "$G/steps.tsv.new" "$G/steps.tsv"
  [[ $SKIP_BUILD == 1 ]] || { grep -v -P '^build\t' "$G/steps.tsv" > "$G/steps.tsv.new"; mv "$G/steps.tsv.new" "$G/steps.tsv"; }
  echo "[gate] --resume: builds $([[ $SKIP_BUILD == 1 ]] && echo kept || echo redone); cases done: $(ls "$G/cases" 2>/dev/null | grep -c '\.done$')"
else
  : > "$G/steps.tsv"; : > "$G/logs/disk_mb.log"
  for c in "${ALL_CASES[@]}"; do rm -f "$G/cases/$c.done" "$G/cases/$c.tsv" "$G/replay/$c.o0.json" "$G/replay/$c.fma.json"; done
fi
printf '%s\t%s\n' "$(date -u +%FT%TZ)" "$([[ $RESUME == 1 ]] && echo resume || echo start)" >> "$G/invocations.tsv"

step() {  # step <name> <command...>: run, log, record the exit code; a failed step never stops the gate
  local name="$1"; shift
  local t0; t0=$(date +%s)
  echo "[gate] $name ..."
  "$@" > "$G/logs/$name.log" 2>&1; local rc=$?
  printf '%s\t%s\t%s\n' "$name" "$rc" "$(( $(date +%s) - t0 ))" >> "$G/steps.tsv"
  echo "[gate] $name rc=$rc ($(( $(date +%s) - t0 )) s)"
}
done_step() { grep -q -P "^$1\t0\t" "$G/steps.tsv"; }

if [[ ! -e external ]]; then
  if [[ -n "${SWG_EXTERNAL:-}" ]]; then ln -s "$SWG_EXTERNAL" external; else scripts/fetch_swan.sh > "$G/logs/fetch.log" 2>&1; fi
fi
GATE_PID=$$
( trap 'kill "${spid:-}" 2>/dev/null || true; exit 0' TERM
  while kill -0 "$GATE_PID" 2>/dev/null; do
    du -sm "$G" 2>/dev/null | cut -f1 >> "$G/logs/disk_mb.log"
    sleep 10 & spid=$!; wait $spid 2>/dev/null || true
  done ) < /dev/null > /dev/null 2>&1 &
MON_PID=$!
trap 'kill "$MON_PID" 2>/dev/null || true' EXIT

# ---- static checks (seconds)
do_imports() { $RUN "$PY" oracle/tools/check_imports.py --selftest && $RUN "$PY" oracle/tools/check_imports.py --out "$G/imports.json"; }
do_quantities() { $RUN "$PY" tools/swgcmp/mkquantities.py external/swan4151/swan4151/swanmain.ftn --verify; }
do_tables() {
  $SWGCMP.mktables --check || return 1
  local f
  for f in outputs state.freerun state.lockstep; do
    grep -q '"status": "PROPOSED' "tests/tolerances/$f.proposed.json" || { echo "status of $f is not PROPOSED"; return 1; }
  done
}
do_selftest() {
  $SWGCMP selftest --out "$G/selftest.json" || return 1
  PYTHONPATH="$ROOT/tools" "$PY" - "$G/selftest.json" <<'EOF'
import sys
from swgcmp.strictjson import load_strict                      # E23 / L0174 item 3: no permissive json.load in the gate
d = load_strict(sys.argv[1])
need = ("unknown-metric-key", "mat-fill-qb-1.0001", "two-lobe-redistribution", "zeroed-jdhs", "zeroed-jdtm", "rtpeak-one-bin-shift",
        "ring-hot-ac2-exposure",
        # critic review 2026-12-06, findings 1 .. 7 and the two unit fixes (dev-record)
        "zeroed-jdhs-1.9e-6", "zeroed-jdtm-1.4e-6", "candidate-format-0.E+01", "candidate-format-4E+02", "stale-peak-indices",
        "last-bin-finite-tps", "case-label-override", "qc2-spelling", "diagnostic-negative-hsig", "windowed-dir",
        "only-dir-missing-hsig", "unregistered-fragment", "second-hotfile-100x-ac2", "restart-time", "vts-closing-tag",
        "specout-duplicate-location", "numbers-2p53", "replay-parity-attestation", "npart-unit", "inrhog-ssurf-unit",
        # lane m1b-v4-prod, L0174 F1 ratification items 1 and 2
        "calm-monotone", "alias1-guard")
bad = [n for n in need if d["named_mutants"].get(n) is not True]
print(f"selftest {d['verdict']}: {d['n_ok']}/{d['n_checks']} checks, {d['mutants_killed']}/{d['mutants']} mutants killed, named {len(need) - len(bad)}/{len(need)}")
sys.exit(0 if d["verdict"] == "PASS" and d["mutants_killed"] == d["mutants"] and d["mutants"] >= 180 and not bad else 1)
EOF
}
do_f2census() {
  local feat=""
  if git show lane/m1a-transport:features.yaml > "$G/features.m1a-transport.yaml" 2>/dev/null \
     || git show origin/lane/m1a-transport:features.yaml > "$G/features.m1a-transport.yaml" 2>/dev/null; then feat="$G/features.m1a-transport.yaml"; fi
  $RUN "$PY" -I tests/tolerances/check_f2_denominator.py tests/tolerances/f2_denominator.yaml external/swan4151/swan4151 $feat
}
do_build() {
  local rc=0
  printf '%s\n' serial inst | xargs -P 2 -I{} $RUN scripts/build_oracle.sh {} || rc=1
  printf '%s\n' o0 o0i fma fmai | xargs -P 2 -I{} $RUN oracle/tools/build_variant.sh {} || rc=1
  local pin have
  pin="$(sed -n 's/^exe_sha256: //p' cmake/oracle_pin.txt)"; have="$(sha256sum oracle/build/serial/swan.exe | cut -d' ' -f1)"
  echo "serial exe $have, pin $pin"
  [[ -n "$pin" && "$pin" == "$have" ]] || rc=1
  builds_intact || rc=1
  return $rc
}
for s in imports quantities tables selftest f2census; do
  paused && break
  step "$s" "do_$s"
done
if [[ $SKIP_BUILD == 0 ]] && ! paused; then step build do_build; fi

# ---- the suite, case by case: generate -> check -> delete
run_pair() {   # run_pair <case> <variant on CORES[0]> <variant on CORES[1]>   (savepoints on for inst / o0i / fmai)
  local c="$1" rc=0 i=0 v pids=()
  shift
  for v in "$@"; do
    ( export SWG_RUN_ROOT="$G/runs" SWG_CPUS="${CORES[$i]}"
      case "$v" in inst|o0i|fmai) export SWG_SP_FILE=sp.swgsp SWG_SP_ITERSTATE=all SWG_SP_VISIT=all ;; *) unset SWG_SP_FILE SWG_SP_ITERSTATE SWG_SP_VISIT ;; esac
      scripts/run_case.sh "$c" "$v" ) &
    pids+=($!); i=$((i + 1))
  done
  for v in "${pids[@]}"; do wait "$v" || rc=1; done
  return $rc
}
clean_case() {  # the regenerable run directories of one case, by exact path
  local c="$1" v
  shift
  for v in "$@"; do
    case "$v" in serial|inst|o0|o0i|fma|fmai) ;; *) continue ;; esac
    [[ -d "$G/runs/$c-$v" ]] && rm -rf -- "$G/runs/$c-$v"
  done
  return 0
}
one_case() {
  local c="$1" rc=0 tw
  local tsv="$G/cases/$c.tsv"; : > "$tsv"
  sstep() { local n="$1"; shift; local t0; t0=$(date +%s); "$@"; local r=$?; printf '%s\t%s\t%s\n' "$n" "$r" "$(( $(date +%s) - t0 ))" >> "$tsv"; return $r; }
  clean_case "$c" "${VARIANTS[@]}"
  sstep run_serial_inst run_pair "$c" serial inst || rc=1
  # the frozen registration (effective options, field manifest, Hmin_m) must be what the regenerated serial oracle gives
  sstep census $SWGCMP twin census --runs "$G/runs" --cases "$c" --out tests/tolerances/fixtures.frozen.json --check || rc=1
  for tw in o0 fma; do
    sstep "run_$tw" run_pair "$c" "$tw" "${tw}i" || rc=1
    sstep "replay_$tw" $SWGCMP twin replay --runs "$G/runs" --case "$c" --twin "$tw" --out "$G/replay/$c.$tw.json" || rc=1
    [[ $KEEP == 1 ]] || clean_case "$c" "$tw" "${tw}i"
  done
  [[ $KEEP == 1 || $rc != 0 ]] || clean_case "$c" serial inst
  if [[ $rc == 0 ]] && ! paused; then printf 'case_done\t0\t0\n' >> "$tsv"; : > "$G/cases/$c.done"; fi
  return $rc
}
do_cases() {
  local rc=0 c
  for c in "${CASES[@]}"; do
    if paused; then echo "PAUSE flag: stopping before $c"; return 75; fi
    if [[ -f "$G/cases/$c.done" ]]; then echo "[case] $c kept (done)"; continue; fi
    local t0; t0=$(date +%s)
    one_case "$c" > "$G/logs/case_$c.log" 2>&1 || rc=1
    echo "[case] $c $([[ -f "$G/cases/$c.done" ]] && echo ok || echo FAILED) ($(( $(date +%s) - t0 )) s; gate dir $(du -sm "$G" | cut -f1) MB)"
    grep -h '^\[replay\]' "$G/logs/case_$c.log" || true
  done
  for c in "${ALL_CASES[@]}"; do [[ -f "$G/cases/$c.done" ]] || { echo "[case] $c not done"; rc=1; }; done
  return $rc
}
do_replay() {
  $SWGCMP twin merge --from "$G/replay" --out "$G/replay_report.json" --check-expectations --compare tests/tolerances/replay_report.json
}
if done_step build && ! paused; then
  step cases do_cases
  paused || step replay do_replay
fi
kill "$MON_PID" 2>/dev/null || true

# ---- verdict
PYTHONPATH="$ROOT/tools" "$PY" - "$G" "$COMMIT" "$T_START" "$KEEP" <<'EOF'
import json, os, sys, time
from swgcmp.strictjson import StrictJSONError, load_strict      # E23 / L0174 item 3: strict reads, allow_nan=False writer
g, commit, t0, keep = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
steps = {}
for l in open(os.path.join(g, "steps.tsv")):
    p = l.rstrip("\n").split("\t")
    if len(p) == 3:
        steps[p[0]] = {"rc": int(p[1]), "seconds": int(p[2])}
need = ("imports", "quantities", "tables", "selftest", "f2census", "build", "cases", "replay")
missing = [s for s in need if s not in steps]
failed = [s for s in need if s in steps and steps[s]["rc"] != 0]
paused = os.path.exists(os.path.join(os.environ["SWG_DATA"], "PAUSE"))
json_errors = {}


def load(fn):
    p = os.path.join(g, fn)
    if not os.path.exists(p):
        return None
    try:
        return load_strict(p)
    except (StrictJSONError, ValueError, OSError) as e:          # duplicate key / 1e309 / NaN / Infinity: fail closed
        json_errors[fn] = str(e)[:300]
        return None


st, rep = load("selftest.json"), load("replay_report.json")
verdict = ("PASS" if not missing and not failed and not json_errors and st is not None and rep is not None
           else ("INTERRUPTED" if paused and not json_errors else "FAIL"))
disk = [int(x) for x in open(os.path.join(g, "logs", "disk_mb.log")).read().split() if x.isdigit()]
cases = sorted(f[:-5] for f in os.listdir(os.path.join(g, "cases")) if f.endswith(".done"))
doc = {"gate": "m1b-tolerances", "commit": commit, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "verdict": verdict,
       "steps": steps, "steps_missing": missing, "steps_failed": failed, "wall_s": int(time.time()) - t0,
       "json_errors": json_errors, "cpus": os.environ.get("SWG_CPUS"), "gpu_commands": 0, "cases_done": len(cases), "cases": cases,
       "disk_peak_mb": max(disk) if disk else None, "kept_runs": keep == "1",
       "selftest": st and {"verdict": st["verdict"], "checks": st["n_checks"], "checks_ok": st["n_ok"], "mutants": st["mutants"],
                           "mutants_killed": st["mutants_killed"], "named_mutants": st["named_mutants"]},
       "replay": rep and {"pairs_replayed": rep["pairs_replayed"], "failed_fields_listed": rep["failed_fields_listed"],
                          "summary": {k: {"pass": v["n_pass"], "fail": v["n_fail"], "strict_diagnostic": len(v["strict_diagnostic"])}
                                      for k, v in rep["summary"].items()},
                          "convergence_flips": rep["convergence_flips"], "savepoints_neutral": rep["savepoints_neutral"],
                          "expectations_ok": rep["expectations_ok"],
                          "expectations": {k: v["ok"] for k, v in rep["expectations"].items()}, "tables": rep["tables"],
                          "comparator": rep["comparator"]}}
with open(os.path.join(g, "gate.json"), "w") as f:
    json.dump(doc, f, indent=1, allow_nan=False)
    f.write("\n")
print(f"[gate] {verdict}: steps failed {failed or 'none'}, missing {missing or 'none'}; cases {len(cases)}/14; "
      f"selftest {st and st['mutants_killed']}/{st and st['mutants']} mutants; replay pairs {rep and rep['pairs_replayed']}; "
      f"disk peak {doc['disk_peak_mb']} MB; {doc['wall_s']} s")
sys.exit(0 if verdict == "PASS" else 1)
EOF
rc=$?
mkdir -p "$SWG_DATA/m1b-tolerances"
cp "$G/gate.json" "$SWG_DATA/m1b-tolerances/gate.json"
if [[ $rc == 0 && $KEEP != 1 ]]; then        # a passed gate leaves no run directory behind (exact paths)
  for c in "${ALL_CASES[@]}"; do clean_case "$c" "${VARIANTS[@]}"; done
  rmdir "$G/runs" 2>/dev/null || true
fi
echo "[gate] $SWG_DATA/m1b-tolerances/gate.json"
exit $rc
