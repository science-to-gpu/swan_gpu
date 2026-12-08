#!/usr/bin/env bash
# Resume-interruption negative test of the ROI step of scripts/gate_f1_fresh_twins.sh (Block-2 review 2026-12-06, Lane A,
# Class A #2).  CPU only, no oracle run: the functions `rmrun` and `do_roi` are extracted from the gate script and driven
# with a stub of fresh_twins.py and run_one that only check that every input a sub-step needs is still on disk.
#
#   test_gate_resume.sh [GATE_SCRIPT]          (default: scripts/gate_f1_fresh_twins.sh of this checkout)
#
# Scenario: do_roi is killed (owner pause) inside the `mutants` step of the 2nd case; `--resume` re-enters do_roi.
# PASS = the resumed run finds every per-case input (serial / o0 / fma) of every case it (re)processes, finishes rc 0,
# writes roi/<case>.done for every case, and the inputs of a case are deleted only after its roi/<case>.done exists.
set -uo pipefail
export LC_ALL=C
HERE="$(cd "$(dirname "$0")" && pwd)"
GATE="${1:-$HERE/../../../scripts/gate_f1_fresh_twins.sh}"
T="$(mktemp -d "${TMPDIR:-/tmp}/ft_resume.XXXXXX")"
cleanup() { [[ -n "$T" && -d "$T" ]] && rm -rf -- "$T"; }
trap cleanup EXIT
FAILS=0
ok() { if eval "$2"; then echo "  ok   $1"; else echo "  FAIL $1"; FAILS=$((FAILS + 1)); fi; }

# the gate's own functions, verbatim
awk '/^rmrun\(\) \{/,/^\}/' "$GATE" > "$T/fns.sh"
awk '/^do_roi\(\) \{/,/^\}/' "$GATE" >> "$T/fns.sh"
grep -q '^do_roi() {' "$T/fns.sh" && grep -q '^rmrun() {' "$T/fns.sh" || { echo "[resume] cannot extract do_roi / rmrun from $GATE"; exit 1; }

cat > "$T/driver.sh" <<'EOF'
set -uo pipefail
G="$1"; W="$G/work"; R="$G/runs"; KEEP=0; RESUME="$2"; CORES=(0 0)
FRESH=(case_a case_b case_c)
LOG="$G/ft.log"
paused() { [[ -e "$G/PAUSE" ]]; }
need() { local d; for d in "$@"; do [[ -d "$R/$d" ]] || { echo "MISSING $d ($ACTION)" >> "$LOG"; return 1; }; done; }
ft_stub() {  # ft_stub <cmd> --runs R --case C [--twin T] --work W
  local cmd="$1" c="" tw=""; shift
  while (( $# )); do case "$1" in --case) c="$2"; shift ;; --twin) tw="$2"; shift ;; esac; shift; done
  ACTION="$cmd $c $tw"; echo "$ACTION" >> "$LOG"
  case "$cmd" in
    derive) return 0 ;;
    roitest) need "$c-serial" "$c-$tw" ;;
    mutants)
      need "$c-serial" "$c-inst" || return 1
      if [[ "$c" == case_b && -e "$G/INTERRUPT" ]]; then rm -f "$G/INTERRUPT"; echo "KILLED in mutants $c" >> "$LOG"; exit 143; fi
      mkdir -p "$W/mutants"; : > "$W/mutants/$c.json" ;;
  esac
}
run_one() { mkdir -p "$R/$1-$2"; }
FT=ft_stub
source "$3"
mkdir -p "$W" "$R"
do_roi; echo "rc=$?" >> "$LOG"
EOF

G="$T/g"; mkdir -p "$G/runs"
for c in case_a case_b case_c; do for v in serial o0 fma; do mkdir -p "$G/runs/$c-$v"; done; done
: > "$G/INTERRUPT"
echo "[resume] gate under test: $GATE"
bash "$T/driver.sh" "$G" 0 "$T/fns.sh"; rc1=$?
echo "  first run rc=$rc1 (killed in mutants of case_b)"
echo "--- resume ---" >> "$G/ft.log"
bash "$T/driver.sh" "$G" 1 "$T/fns.sh"; rc2=$?
RES="$(sed -n '/^--- resume ---$/,$p' "$G/ft.log")"
ok "first run was interrupted (simulated pause kill)" "[[ $rc1 -ne 0 ]] && grep -q KILLED '$G/ft.log'"
ok "resumed do_roi finds every per-case input (no MISSING)" "! grep -q '^MISSING' <<< \"\$RES\""
ok "resumed do_roi returns 0" "grep -q '^rc=0$' <<< \"\$RES\""
for c in case_a case_b case_c; do
  ok "roi/$c.done written" "[[ -f '$G/roi/$c.done' ]]"
  ok "$c inputs deleted after done" "[[ ! -e '$G/runs/$c-serial' && ! -e '$G/runs/$c-o0' && ! -e '$G/runs/$c-fma' && ! -e '$G/runs/$c-inst' ]]"
done
ok "case_a (done before the kill) is not reprocessed on resume" "! grep -q '^roitest case_a' <<< \"\$RES\""
ok "case_b (killed mid-step) is redone on resume" "grep -q '^mutants case_b' <<< \"\$RES\""
echo "[resume] log:"; sed 's/^/    /' "$G/ft.log"
echo "[resume] $([[ $FAILS == 0 ]] && echo PASS || echo FAIL): $FAILS failed check(s)"
exit $(( FAILS > 0 ))
