#!/usr/bin/env bash
# Gate of lanes m1b-roi-ratify / m1b-swgcmp-followup (dev-record): fresh untouched serial-twin
# evidence for F1 ratification.  CPU only: this script starts NO GPU command (gpu_commands = 0; CUDA_VISIBLE_DEVICES is
# emptied for every child).
#
#   scripts/gate_f1_fresh_twins.sh [--resume] [--keep] [--write]
#       -> $SWG_GATE_ROOT/<commit12>[-dirty]/gate.json, copied to $SWG_DATA/$SWG_GATE_LANE/gate.json
#   --write   also writes the three reports into tests/tolerances/fresh_twins/ (author run; the clean gate never writes
#             the tree, it REPRODUCES the committed reports)
#
# Pre-registration: tests/tolerances/fresh_twins/preregistration.json (f8bb439 + amendment_L0148 + amendment_swgcmp_followup).
# Pass criteria (all):
#   untouched    zero diff against the lane base (LANE_BASE) in every path the lane does not own: src/ host/ cmake/ oracle/
#                tests/cases/ tests/oracle/ tools/swgio/ features.yaml CMakeLists.txt; the committed tables and the
#                ratification manifest are reproduced byte for byte by `python -m swgcmp.mktables --check` and are status
#                PROPOSED; the pre-registration keeps the 5f97649 bytes before amendment_swgcmp_followup
#   build        serial, inst, o0, o0i, fma, fmai built from the pristine tarball + oracle/patches; serial exe == pin
#   register     per fresh deck (9): serial == pin, serial outputs == tests/cases/<case>/case.json reference outputs,
#                inst outputs == serial; fixture entry (twin census rule) + exception masks (mkexcmask rule) from the serial
#                run alone == the committed registration; the scratch tables of the `registered` view are JSON-identical
#                to the committed ones (registration reproduced)
#   cases        per fresh deck: inst / o0 / o0i / fma / fmai runs, twin replay of both pairs in both views (actual judge,
#                three tables), ROI strata, JDHS trace; savepoint runs deleted right after (generate -> check -> delete)
#   canairy      canairy_nest inst + fmai with lockstep savepoints only (iteration 1): JDHS trace of the 5.52x location
#   roi          ROI rows re-derived from the roi_calibration decks (f8bb439 rule) == the committed bounded rows, the actual
#                judge (committed rows) on every twin pair, QB + UBOT + Ssurf qualified on 4/4 holdout pairs with all six
#                strata, the ROI negative witnesses (5/5 families incl. signed DISSURF) + Q1 control (L0148) + the
#                finite-energy Dspr / Dir witnesses on every deck;
#                per-case checkpoint roi/<case>.done, the case's inputs deleted only after it
#   reports      the three reports merge (merge_errors with the nine fresh decks: parity attestations, run / deck / pin /
#                judge / table identities) and reproduce the committed tests/tolerances/fresh_twins/*.json (stable fields)
#                ; the merge REFUSES to write while the ROI evidence is incomplete (exact 2 x 2 holdout set, strata keys,
#                mutant keys, L0148 Q1 checks)
#   selftest     after reports, on this run's ROI report: incomplete holdout / strata / mutant evidence never qualifies
#                and merge refuses to write; the L0148 Q1 predicates accept only the pre-registered verdict + reason; the
#                ROI step resumes after a kill without missing inputs (tests/tolerances/fresh_twins/test_*.{py,sh}); the
#                comparator self-test (python -m swgcmp selftest: every named mutant killed); this script's own JSON readers
#                (verdict scorer, do_untouched) fail closed on duplicate keys / 1e309 / NaN / Infinity / non-literal flags
#                (tests/tolerances/fresh_twins/test_gate_scorer.py, Block-3 review 2026-12-07)
#   strict json  every JSON document this script reads goes through swgcmp.strictjson.load_strict (criterion
#                reports_strict_json: the three reports parse strictly and have the expected schema); gate.json is written
#                with allow_nan=False
#   jdhs         iteration 1 under the committed lockstep row (F_stopc floor): every savepoint twin PASSes, the three
#                negative witnesses (energetic / low-energy consistent 3x-budget shift, zeroed update) are KILLED on every
#                deck, and the F_stopc worst ratio over every record incl. canairy_nest is <= 1 / 6.9
# A twin pair that FAILS a table does not fail the gate: it is evidence, listed with location in the report.
#
# DISK: lane directory <= 5 GiB while running (target peak <= 3 GiB): serial + pristine twins are a few MB per deck and
# are kept until the ROI step; savepoint runs (inst, o0i, fmai) exist for one deck at a time.  At the end only gate.json,
# the reports and logs remain.  --keep keeps run directories.  --resume continues an interrupted gate of the SAME commit
# (owner pause rule): cases with cases/<case>.done and ROI cases with roi/<case>.done are kept.
#   SWG_GATE_LANE  default m1b-swgcmp-followup   SWG_GATE_ROOT  default $SWG_DATA/$SWG_GATE_LANE/gate
#   SWG_EXTERNAL   directory to link as external/ if missing
set -uo pipefail
export LC_ALL=C
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export SWG_CPUS="${SWG_CPUS:-3,9}"
export SWG_CPUS_TIMING="${SWG_CPUS_TIMING:-${SWG_CPUS%%,*}}"
source "$ROOT/scripts/host.sh"                   # $SWG_DATA, toolchain; refuses to load while the owner pause flag exists
export CUDA_VISIBLE_DEVICES=""                   # CPU-only lane: no child can open a GPU context
KEEP=0; RESUME=0; WRITE=0
for a in "$@"; do
  case "$a" in
    --keep) KEEP=1 ;; --resume) RESUME=1 ;; --write) WRITE=1 ;;
    -h|--help) sed -n '2,53p' "$0"; exit 0 ;;
    *) echo "[gate] unknown argument: $a" >&2; exit 2 ;;
  esac
done
PY="${SWG_PY:-python3}"; export SWG_PY="$PY"
for t in gfortran gcc perl make taskset timeout sha256sum git "$PY"; do
  command -v "$t" >/dev/null 2>&1 || { echo "[gate] $t not on PATH" >&2; exit 2; }
done
COMMIT="$(git rev-parse --short=12 HEAD)"
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || COMMIT="$COMMIT-dirty"
LANE="${SWG_GATE_LANE:-m1b-swgcmp-followup}"
GROOT="${SWG_GATE_ROOT:-$SWG_DATA/$LANE/gate}"
G="$GROOT/$COMMIT"
IFS=, read -r -a _cpu <<< "$SWG_CPUS"
if (( ${#_cpu[@]} >= 2 )); then CORES=("${_cpu[0]}" "${_cpu[1]}"); else CORES=("$SWG_CPUS" "$SWG_CPUS"); fi
RUN="nice -n 19 taskset -c $SWG_CPUS"
FT="$RUN $PY tests/tolerances/fresh_twins/fresh_twins.py"
PREREG=tests/tolerances/fresh_twins/preregistration.json
LANE_BASE=ee0bf2383b69307d22cb006812d172431d3b6074     # main at the dispatch of lane m1b-swgcmp-followup (L0161)
# every JSON document this script reads goes through swgcmp.strictjson (FINDINGS E21 (a): duplicate member names at any depth,
# 1e309, NaN, Infinity are rejected) and every document it writes uses allow_nan=False; a strict-parse error fails closed
STRICT_PY="import sys; sys.path.insert(0, 'tools'); from swgcmp.strictjson import load_strict, StrictJSONError"
FRESH_TXT="$("$PY" -c "$STRICT_PY
d = load_strict(sys.argv[1])['decks']['fresh']
assert isinstance(d, list) and d and all(isinstance(c, str) and c for c in d), d
print('\n'.join(d))" "$PREREG")" || { echo "[gate] $PREREG: fresh deck list unreadable (strict JSON)" >&2; exit 2; }
mapfile -t FRESH <<< "$FRESH_TXT"
VARIANTS=(serial inst o0 o0i fma fmai)
if [[ $RESUME == 1 && ! -f "$G/steps.tsv" ]]; then echo "[gate] --resume: no interrupted gate of $COMMIT under $G" >&2; exit 2; fi
mkdir -p "$G/logs" "$G/runs" "$G/work" "$G/cases"
W="$G/work"; R="$G/runs"
T_START=$(date +%s)
paused() { [[ -e "$SWG_DATA/PAUSE" ]]; }
if [[ $RESUME == 0 ]]; then : > "$G/steps.tsv"; : > "$G/logs/disk_mb.log"; rm -f "$G"/cases/*.done "$G"/roi/*.done; fi
printf '%s\t%s\n' "$(date -u +%FT%TZ)" "$([[ $RESUME == 1 ]] && echo resume || echo start)" >> "$G/invocations.tsv"
step() {  # step <name> <command...>: run, log, record the exit code
  local name="$1"; shift
  local t0; t0=$(date +%s)
  echo "[gate] $name ..."
  "$@" > "$G/logs/$name.log" 2>&1; local rc=$?
  printf '%s\t%s\t%s\n' "$name" "$rc" "$(( $(date +%s) - t0 ))" >> "$G/steps.tsv"
  echo "[gate] $name rc=$rc ($(( $(date +%s) - t0 )) s)"
  return $rc
}
done_step() { grep -q -P "^$1\t0\t" "$G/steps.tsv"; }

# oracle builds go to the gate's scratch (never into a checkout on the home disk tree): oracle/build -> $G/oracle_build
if [[ ! -e oracle/build ]]; then mkdir -p "$G/oracle_build"; ln -s "$G/oracle_build" oracle/build; fi
if [[ ! -e external ]]; then
  if [[ -n "${SWG_EXTERNAL:-}" ]]; then ln -s "$SWG_EXTERNAL" external; else scripts/fetch_swan.sh > "$G/logs/fetch.log" 2>&1; fi
fi
GATE_PID=$$
( trap 'kill "${spid:-}" 2>/dev/null || true; exit 0' TERM
  while kill -0 "$GATE_PID" 2>/dev/null; do
    du -sm "$SWG_DATA/$LANE" 2>/dev/null | cut -f1 >> "$G/logs/disk_mb.log"
    sleep 5 & spid=$!; wait $spid 2>/dev/null || true
  done ) < /dev/null > /dev/null 2>&1 &
MON_PID=$!
trap 'kill "$MON_PID" 2>/dev/null || true' EXIT

# ---------------------------------------------------------------------------------------------------- static checks
do_selftest() {  # negative tests of the reducer (on THIS run's ROI report), the L0148 Q1 predicates and the ROI resume checkpoint
  local rc=0 ev="$G/reports/roi_qualification_evidence.json"
  [[ $WRITE == 1 ]] && ev="tests/tolerances/fresh_twins/roi_qualification_evidence.json"
  $RUN "$PY" tests/tolerances/fresh_twins/test_fresh_twins.py --evidence "$ev" || rc=1
  $RUN bash tests/tolerances/fresh_twins/test_gate_resume.sh "$ROOT/scripts/gate_f1_fresh_twins.sh" || rc=1
  # this script's own JSON readers (verdict scorer + do_untouched) on THIS run's reports: duplicate keys / 1e309 / NaN /
  # Infinity / non-literal flags fail closed; the clean reports PASS (positive control)
  $RUN "$PY" tests/tolerances/fresh_twins/test_gate_scorer.py --gate "$ROOT/scripts/gate_f1_fresh_twins.sh" \
    --reports "$(dirname "$ev")" --out "$G/scorer_selftest.json" || rc=1
  ( cd tools && $RUN "$PY" -m swgcmp selftest --out "$G/selftest.json" ) || rc=1
  return $rc
}
do_untouched() {
  local rc=0
  git cat-file -e "$LANE_BASE^{commit}" || { echo "lane base $LANE_BASE not in the repository"; return 1; }
  git diff --stat --exit-code "$LANE_BASE" -- src host cmake oracle tests/cases tests/oracle tools/swgio features.yaml CMakeLists.txt || rc=1
  ( cd tools && "$PY" -m swgcmp.mktables --check ) || rc=1          # tables + ratification manifest = the generator's output
  "$PY" - "$PREREG" <<'EOF' || rc=1
import hashlib, subprocess, sys
sys.path.insert(0, "tools")
from swgcmp.strictjson import load_strict, StrictJSONError
bad = 0
try:
    p = load_strict(sys.argv[1])
except (OSError, ValueError) as e:                                   # StrictJSONError is a ValueError
    print(f"preregistration: not strict JSON ({e}): FAIL"); sys.exit(1)
for fn in ("outputs.proposed.json", "state.freerun.proposed.json", "state.lockstep.proposed.json", "ratification_manifest.json"):
    try:
        st = load_strict("tests/tolerances/" + fn).get("status", "")
    except (OSError, ValueError, AttributeError) as e:
        st, err = "", e
    else:
        err = None
    ok = err is None and isinstance(st, str) and st.startswith("PROPOSED")
    bad += not ok
    print(f"{fn}: status {str(st)[:30]!r}: {'ok' if ok else 'FAIL'}" + (f" (not strict JSON: {err})" if err else ""))
am = p["amendment_swgcmp_followup"]["original"]
old = subprocess.run(["git", "show", f"{am['commit']}:{sys.argv[1]}"], capture_output=True, check=True).stdout
now = open(sys.argv[1], "rb").read()
ok = hashlib.sha256(old).hexdigest() == am["sha256"] and now.startswith(old.rstrip()[:-1].rstrip())
bad += not ok
print(f"preregistration: {am['commit']} bytes kept before amendment_swgcmp_followup: {'ok' if ok else 'FAIL'}")
sys.exit(1 if bad else 0)
EOF
  grep -nE '(^|[^#]*)(gpu_run\.sh|nvidia-smi|nvcc)' "$0" | grep -v '^\s*[0-9]*:\s*#' | grep -vE 'grep -nE|no GPU command|gpu_commands' && rc=1
  return $rc
}
builds_intact() {
  local v
  for v in "${VARIANTS[@]}"; do
    [[ -x oracle/build/$v/swan.exe && -f oracle/build/$v.fingerprint ]] || return 1
    [[ "$(sha256sum "oracle/build/$v/swan.exe" | cut -d' ' -f1)" == "$(sed -n 's/^exe_sha256: //p' "oracle/build/$v.fingerprint")" ]] || return 1
  done
}
do_build() {
  local rc=0 pin have
  printf '%s\n' serial inst | xargs -P 2 -I{} $RUN scripts/build_oracle.sh {} || rc=1
  printf '%s\n' o0 o0i fma fmai | xargs -P 2 -I{} $RUN oracle/tools/build_variant.sh {} || rc=1
  pin="$(sed -n 's/^exe_sha256: //p' cmake/oracle_pin.txt)"; have="$(sha256sum oracle/build/serial/swan.exe | cut -d' ' -f1)"
  echo "serial exe $have, pin $pin"
  [[ -n "$pin" && "$pin" == "$have" ]] || rc=1
  builds_intact || rc=1
  for v in "${VARIANTS[@]}"; do echo "$v $(sha256sum oracle/build/$v/swan.exe | cut -d' ' -f1)"; done
  # build trees are regenerable scratch: keep only the executables and fingerprints
  for v in "${VARIANTS[@]}"; do
    find "oracle/build/$v" -mindepth 1 -maxdepth 1 ! -name swan.exe -exec rm -rf -- {} + 2>/dev/null || true
  done
  return $rc
}

run_one() {  # run_one <case> <variant> <cpu> [savepoint selection: all | it1]
  local c="$1" v="$2" cpu="$3" sel="${4:-}"
  ( export SWG_RUN_ROOT="$R" SWG_CPUS="$cpu"
    case "$sel" in
      all) export SWG_SP_FILE=sp.swgsp SWG_SP_ITERSTATE=all SWG_SP_VISIT=all ;;
      it1) export SWG_SP_FILE=sp.swgsp SWG_SP_ITERSTATE=1:1 SWG_SP_VISIT=none ;;
      *) unset SWG_SP_FILE SWG_SP_ITERSTATE SWG_SP_VISIT ;;
    esac
    scripts/run_case.sh "$c" "$v" )
}
pair() {  # pair "<case> <variant> [sel]" "<case> <variant> [sel]": two runs, one per core
  local rc=0 a b
  read -r -a a <<< "$1"; read -r -a b <<< "$2"
  run_one "${a[0]}" "${a[1]}" "${CORES[0]}" "${a[2]:-}" & local p1=$!
  run_one "${b[0]}" "${b[1]}" "${CORES[1]}" "${b[2]:-}" & local p2=$!
  wait $p1 || rc=1; wait $p2 || rc=1
  return $rc
}
rmrun() {  # rmrun <case> <variant...>: delete run directories by exact path
  local c="$1" v; shift
  for v in "$@"; do
    case "$v" in serial|inst|o0|o0i|fma|fmai) [[ -d "$R/$c-$v" ]] && rm -rf -- "$R/$c-$v" ;; esac
  done
  return 0
}

# ------------------------------------------------------------------------------------------------ phase 1: register
do_register() {
  local rc=0 c
  for c in "${FRESH[@]}"; do
    paused && return 75
    if [[ -f "$W/register/$c.json" && $RESUME == 1 && -d "$R/$c-serial" ]]; then echo "[register] $c kept"; continue; fi
    rmrun "$c" serial inst
    pair "$c serial" "$c inst all" || rc=1
    $FT register --runs "$R" --case "$c" --work "$W" || rc=1
    rmrun "$c" inst                                   # serial stays (reference of every output comparison)
  done
  return $rc
}
do_tables() { $FT tables --work "$W"; }

# --------------------------------------------------------------------------------- phase 2: per deck, generate/check/delete
one_case() {
  local c="$1" rc=0 tw
  rmrun "$c" inst o0 o0i fma fmai
  pair "$c inst all" "$c o0" || rc=1
  pair "$c o0i all" "$c fma" || rc=1
  run_one "$c" fmai "${CORES[0]}" all || rc=1
  for tw in o0 fma; do
    $FT replay --runs "$R" --case "$c" --twin "$tw" --work "$W" || rc=1
    $FT roi --runs "$R" --case "$c" --twin "$tw" --work "$W" || rc=1
    $FT jdhs --runs "$R" --case "$c" --twin "$tw" --work "$W" || rc=1
  done
  du -sm "$R" | sed 's/^/[case] runs MB before delete: /'
  [[ $KEEP == 1 ]] || rmrun "$c" inst o0i fmai     # savepoint runs; serial / o0 / fma (outputs only) stay for the ROI step
  return $rc
}
do_cases() {
  local rc=0 c
  for c in "${FRESH[@]}"; do
    paused && return 75
    if [[ -f "$G/cases/$c.done" ]]; then echo "[case] $c kept (done)"; continue; fi
    local t0; t0=$(date +%s)
    if one_case "$c" > "$G/logs/case_$c.log" 2>&1; then : > "$G/cases/$c.done"; else rc=1; fi
    echo "[case] $c $([[ -f "$G/cases/$c.done" ]] && echo ok || echo FAILED) ($(( $(date +%s) - t0 )) s)"
    grep -hE '^\[(replay|roi|jdhs)\]' "$G/logs/case_$c.log" || true
  done
  return $rc
}
do_canairy() {
  local rc=0
  rmrun canairy_nest inst fmai
  pair "canairy_nest inst it1" "canairy_nest fmai it1" || rc=1
  $FT jdhs --runs "$R" --case canairy_nest --twin fma --work "$W" --lockstep-only || rc=1
  du -sm "$R" | sed 's/^/[canairy] runs MB before delete: /'
  [[ $KEEP == 1 ]] || rmrun canairy_nest inst fmai
  return $rc
}

# ---------------------------------------------------------------------------------------------- phase 3: ROI + mutants
do_roi() {  # per-case checkpoint roi/<case>.done; a case's inputs are deleted ONLY after its checkpoint exists (resume-safe)
  local rc=0 c tw crc
  mkdir -p "$G/roi"
  $FT derive --work "$W" || return 1
  for c in "${FRESH[@]}"; do
    paused && return 75
    if [[ -f "$G/roi/$c.done" ]]; then echo "[roi] $c kept (done)"; continue; fi
    crc=0
    for tw in o0 fma; do $FT roitest --runs "$R" --case "$c" --twin "$tw" --work "$W" || crc=1; done
    rmrun "$c" inst
    run_one "$c" inst "${CORES[0]}" it1 || crc=1        # lockstep savepoints of the reference for the Q1 exclusion check
    $FT mutants --runs "$R" --case "$c" --work "$W" || crc=1
    if [[ $crc == 0 ]]; then
      : > "$G/roi/$c.done"
      [[ $KEEP == 1 ]] || rmrun "$c" inst o0 fma serial
    else
      rc=1                                              # inputs kept: a rerun / --resume redoes this case
    fi
  done
  return $rc
}
do_reports() {
  local out="$G/reports"
  if [[ $WRITE == 1 ]]; then out="tests/tolerances/fresh_twins"; fi
  $FT merge --work "$W" --out "$out" $([[ $WRITE == 1 ]] || echo "--compare tests/tolerances/fresh_twins")
}

if ! paused; then
  step untouched do_untouched
  if [[ $RESUME == 1 ]] && done_step build && builds_intact; then echo "[gate] builds kept"; else step build do_build; fi
fi
if done_step build && ! paused; then
  done_step register || step register do_register
  done_step tables || step tables do_tables
  if done_step tables; then
    step cases do_cases
    paused || done_step canairy || step canairy do_canairy
    paused || step roi do_roi
    paused || step reports do_reports
    paused || step selftest do_selftest
  fi
fi
kill "$MON_PID" 2>/dev/null || true

# ---------------------------------------------------------------------------------------------------------- verdict
"$PY" - "$G" "$COMMIT" "$T_START" "$WRITE" <<'EOF'
import json, os, sys, time
sys.path.insert(0, "tools")
from swgcmp.strictjson import load_strict
g, commit, t0, write = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4] == "1"
steps = {}
for l in open(os.path.join(g, "steps.tsv")):
    p = l.rstrip("\n").split("\t")
    if len(p) == 3:
        steps[p[0]] = {"rc": int(p[1]), "seconds": int(p[2])}
need = ("untouched", "build", "register", "tables", "cases", "canairy", "roi", "reports", "selftest")
missing = [s for s in need if s not in steps]
failed = [s for s in need if s in steps and steps[s]["rc"] != 0]
rdir = "tests/tolerances/fresh_twins" if write else os.path.join(g, "reports")
json_errors = {}
def load(fn):  # strict (duplicate member names, 1e309, NaN, Infinity rejected); unreadable / not an object -> None + error
    p = os.path.join(rdir, fn)
    if not os.path.exists(p):
        return None
    try:
        d = load_strict(p)
    except (OSError, ValueError) as e:                               # StrictJSONError is a ValueError
        json_errors[fn] = f"{type(e).__name__}: {e}"
        return None
    if not isinstance(d, dict):
        json_errors[fn] = f"top level is {type(d).__name__}, not an object"
        return None
    return d
fr, roi, jd = load("fresh_replay_report.json"), load("roi_qualification_evidence.json"), load("jdhs_low_energy_trace.json")
crit = {}
crit["gpu_commands_zero"] = True
crit["reports_strict_json"] = not json_errors and None not in (fr, roi, jd)
crit["steps_green"] = not missing and not failed
T = lambda x: x is True                     # a flag counts only as the JSON literal true (never a truthy string / number / object)
def report_criteria():                      # a missing key or a wrong type anywhere -> KeyError / TypeError / AttributeError
    c = {}
    c["serial_pin_and_parity_all_decks"] = bool(fr and T(fr["parity_all"]) and len([v for v in fr["parity"].values() if v]) == 9)
    c["merge_ok_both_views"] = bool(fr and T(fr["committed"]["merge_ok"]) and T(fr["registered"]["merge_ok"]))
    c["registration_reproduced"] = bool(fr and T(fr["views"]["registered_identity"]["ok"]))
    c["roi_mutant_families_killed_5_of_5"] = bool(roi and type(roi["mutant_families_killed"]) is int and roi["mutant_families_killed"] == 5)
    c["roi_trap_families_killed"] = bool(roi and roi.get("trap_families_killed") and all(T(v) for v in roi["trap_families_killed"].values()))
    c["roi_committed_rows_reproduced"] = bool(roi and all(T(roi["verdict"].get(q, {}).get("committed_rows_reproduced")) for q in ("Qb", "Ssurf", "Ubot")))
    c["roi_qualified_QB_UBOT_Ssurf"] = bool(roi and all(T(roi["verdict"].get(q, {}).get("qualified_binary_scope")) for q in ("Qb", "Ssurf", "Ubot")))
    c["jdhs_judge_twins_pass"] = bool(jd and T(jd["summary"].get("judge_all_twins_pass")))
    c["jdhs_judge_mutants_killed"] = bool(jd and T(jd["summary"].get("judge_all_mutants_killed"))
                                          and {"jdhs_energetic_3x_budget", "jdhs_low_energy_3x_budget", "jdhs_zeroed_update"}
                                          <= set(jd["summary"].get("judge_mutant_kinds_killed", [])))
    c["jdhs_F_stopc_headroom_ge_6p9"] = bool(jd and T(jd["summary"].get("F_stopc_headroom_ge_6p9")))
    c["roi_evidence_complete"] = bool(roi and T(roi.get("completeness", {}).get("ok")) and not roi["completeness"].get("errors"))
    c["lconv_model_reproduces_iter_conv"] = bool(jd and T(jd["summary"].get("stopping", {}).get("model_reproduces_iter_conv")))
    return c
REPORT_CRIT = ("serial_pin_and_parity_all_decks", "merge_ok_both_views", "registration_reproduced", "roi_mutant_families_killed_5_of_5",
               "roi_trap_families_killed", "roi_committed_rows_reproduced", "roi_qualified_QB_UBOT_Ssurf", "jdhs_judge_twins_pass",
               "jdhs_judge_mutants_killed", "jdhs_F_stopc_headroom_ge_6p9", "roi_evidence_complete", "lconv_model_reproduces_iter_conv")
try:
    crit.update(report_criteria())
except (KeyError, TypeError, AttributeError, ValueError) as e:
    json_errors["schema"] = f"{type(e).__name__}: {e}"
    crit["reports_strict_json"] = False
    crit.update({k: False for k in REPORT_CRIT})
crit["selftest_negative_tests"] = "selftest" in steps and steps["selftest"]["rc"] == 0
crit["reports_reproduced"] = (not write) and "reports" in steps and steps["reports"]["rc"] == 0
crit["untouched"] = "untouched" in steps and steps["untouched"]["rc"] == 0
crit["dirty_false"] = not commit.endswith("-dirty")
disk = [int(x) for x in open(os.path.join(g, "logs", "disk_mb.log")).read().split() if x.isdigit()]
ok = all(v for k, v in crit.items() if k not in ("reports_reproduced", "dirty_false")) and (write or (crit["reports_reproduced"] and crit["dirty_false"]))
verdict = "PASS" if ok else ("INTERRUPTED" if os.path.exists(os.path.join(os.environ["SWG_DATA"], "PAUSE")) else "FAIL")
doc = {"gate": "m1b-swgcmp-followup (F1 fresh twins)", "commit": commit, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
       "mode": "author --write" if write else "reproduce", "verdict": verdict, "criteria": crit, "steps": steps,
       "steps_missing": missing, "steps_failed": failed, "wall_s": int(time.time()) - t0, "cpus": os.environ.get("SWG_CPUS"),
       "gpu_commands": 0, "lane_disk_peak_mb": max(disk) if disk else None, "json_errors": json_errors}
def section(fn):                            # report summaries for the record; a malformed report gives null, never a crash
    try:
        return fn()
    except (KeyError, TypeError, AttributeError, ValueError):
        return None
doc["summary"] = section(lambda: fr and {"pairs": fr["registered"]["pairs_replayed"],
                          "committed": {k: (v["n_pass"], v["n_fail"]) for k, v in fr["committed"]["summary"].items()},
                          "registered": {k: (v["n_pass"], v["n_fail"]) for k, v in fr["registered"]["summary"].items()},
                          "tolerance_row_failures_registered": len(fr["registered"]["tolerance_row_failures"]),
                          "convergence_flips": fr["registered"]["convergence_flips"]})
doc["roi"] = section(lambda: roi and {"verdict": {q: {k: v for k, v in x.items() if k != "holdout_binary_judge_reasons"} for q, x in roi["verdict"].items()},
                       "mutant_families_killed": roi["mutant_families_killed"], "trap_families_killed": roi.get("trap_families_killed")})
doc["jdhs"] = section(lambda: jd and jd["summary"])
with open(os.path.join(g, "gate.json"), "w") as f:
    json.dump(doc, f, indent=1, allow_nan=False)    # strict readers: no bare NaN / Infinity in gate.json
    f.write("\n")
print(f"[gate] {verdict}: {crit}; json errors {json_errors or 'none'}; steps failed {failed or 'none'} missing {missing or 'none'}; lane disk peak {doc['lane_disk_peak_mb']} MB; {doc['wall_s']} s")
sys.exit(0 if verdict == "PASS" else 1)
EOF
rc=$?
cp "$G/gate.json" "$SWG_DATA/$LANE/gate.json"
if [[ $rc == 0 && $KEEP != 1 ]]; then                 # a passed gate leaves no run directory or build behind (exact paths)
  [[ -d "$G/runs" ]] && rm -rf -- "$G/runs"
  [[ -d "$G/work" ]] && rm -rf -- "$G/work"
  [[ -d "$G/oracle_build" ]] && rm -rf -- "$G/oracle_build"
  [[ -L oracle/build && "$(readlink oracle/build)" == "$G/oracle_build" ]] && rm -f -- oracle/build
fi
echo "[gate] $SWG_DATA/$LANE/gate.json"
exit $rc
