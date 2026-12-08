#!/usr/bin/env bash
# Resume test of scripts/gate_m1b_nl.sh (Pass-2 probe same_binding_after_producer_failure).
# Runs the REAL gate script + summarizer (from the worktree, or from git revision --rev REV for fail-first evidence)
# in a throw-away stub world: builds, cuobjdump, oracle, fixtures, hosted runs and every nl_v0 / nl_vram / proddiff /
# cmp_run producer are stubs that replay a real gate's saved step evidence (default $SWG_DATA/m1b-nl-triad/gate_r1/steps).
# No compiler, no GPU, no oracle run; a few seconds of CPU.
#   run 1: the stub GPU wrapper times out (rc 124) on m1b_nl_triad.cuda.levels once
#          → want: NO m1b_nl_triad.done, m1b_nl_triad_lta.done written, gate verdict FAIL
#   run 2: same binding, nothing changed → want: m1b_nl_triad re-run (not skipped), lta skipped, verdict PASS
#   run 3: same binding, saved lta evidence turned failing (rc 124) under a valid lta.done
#          → want: lta re-run (a marker never vouches for failing evidence), m1b_nl_triad skipped, verdict PASS
#   run 4 (r3): saved m1b_nl_triad evidence gets a duplicate member "seconds":1e309 before the genuine one, valid .done
#          → want: m1b_nl_triad re-run (json keeps the last member; the strict loader must reject the duplicate)
#   run 5 (r3): lta re-run forced (stale saved rc) and its producer emits a duplicate nested "tasks":1e309 member once
#          → want: NO m1b_nl_triad_lta.done written by --mark-done, gate verdict FAIL; run 6: lta redone, PASS
# Usage: tests/m1b_nl/test_gate_resume.sh [--rev REV] [--evidence STEPS_DIR] [--json OUT.json]
set -euo pipefail
export LC_ALL=C
HERE="$(cd "$(dirname "$0")" && pwd)"; REAL="$(cd "$HERE/../.." && pwd)"
source "$REAL/scripts/host.sh"
REV=""; EVID="$SWG_DATA/m1b-nl-triad/gate_r1/steps"; JOUT=""
while [[ $# -gt 0 ]]; do
  case "$1" in --rev) REV="$2"; shift 2 ;; --evidence) EVID="$2"; shift 2 ;; --json) JOUT="$2"; shift 2 ;;
    *) echo "unknown arg $1" >&2; exit 2 ;; esac
done
[[ -f "$EVID/m1b_nl_triad.cpu.serial.json" && -f "$EVID/release_dso.json" ]] || { echo "no gate evidence in $EVID" >&2; exit 2; }
mkdir -p "$SWG_DATA/m1b-nl-triad"
TMP="$(mktemp -d "$SWG_DATA/m1b-nl-triad/resume_test.XXXXXX")"
trap 'rm -rf -- "$TMP"' EXIT
R="$TMP/root"; B="$TMP/stubbin"
mkdir -p "$R"/{scripts,tests/m1b_nl,tests/m1a,tests/cases,cmake,src/abi} "$B" "$TMP/data"

# ---- code under test ----
if [[ -n "$REV" ]]; then
  git -C "$REAL" show "$REV:scripts/gate_m1b_nl.sh" > "$R/scripts/gate_m1b_nl.sh"
  git -C "$REAL" show "$REV:tests/m1b_nl/gate_summary.py" > "$R/tests/m1b_nl/gate_summary.py"
else
  cp "$REAL/scripts/gate_m1b_nl.sh" "$R/scripts/"; cp "$REAL/tests/m1b_nl/gate_summary.py" "$R/tests/m1b_nl/"
fi
chmod +x "$R/scripts/gate_m1b_nl.sh"
cp -r "$REAL/tests/cases/m1b_nl_triad" "$REAL/tests/cases/m1b_nl_triad_lta" "$R/tests/cases/"
cp "$REAL/cmake/oracle_pin.txt" "$R/cmake/"; cp "$REAL/src/abi/swg.map" "$R/src/abi/"

# ---- stub world (replays $STUB_EVID) ----
cat > "$R/scripts/host.sh" <<EOF
export SWG_DATA="$TMP/data" SWG_CPUS="${SWG_CPUS%%,*}" LC_ALL=C PATH="$B:\$PATH"
EOF
cat > "$R/scripts/gpu_run.sh" <<'EOF'
#!/usr/bin/env bash
while [[ $# -gt 0 && "$1" != "--" ]]; do shift; done; shift
if [[ -n "${STUB_FAIL_ONCE:-}" && ! -e "$STUB_FAIL_ONCE" && "$*" == *"/m1b_nl_triad.cuda.levels.json"* ]]; then
  touch "$STUB_FAIL_ONCE"; exit 124   # wrapper timeout before the producer wrote anything
fi
exec "$@"
EOF
cat > "$R/scripts/install_runtime.sh" <<'EOF'
#!/usr/bin/env bash
mkdir -p "$2/bin" "$2/lib"; touch "$2/bin/swangpu" "$2/bin/swangpu_prod"
EOF
cat > "$B/nl_v0_stub" <<'EOF'
#!/usr/bin/env bash
js=""; dump=""
while [[ $# -gt 0 ]]; do case "$1" in --json) js="$2"; shift ;; --dump) dump="$2"; shift ;; esac; shift; done
[[ -n "$dump" ]] && : > "$dump"
[[ -z "$js" ]] && exit 0
n="$(basename "$js" .json)"
cp "$STUB_EVID/$n.json" "$js"
if [[ -n "${STUB_DUP_ONCE:-}" && ! -e "$STUB_DUP_ONCE" && "$n" == m1b_nl_triad_lta.cpu.levels ]]; then
  touch "$STUB_DUP_ONCE"; sed -i '0,/"tasks":/s//"tasks":1e309,"tasks":/' "$js"   # duplicate non-finite member once
fi
cat "$STUB_EVID/$n.err" >&2 2>/dev/null || true
exit "$(cat "$STUB_EVID/$n.rc")"
EOF
cat > "$B/nl_vram_stub" <<'EOF'
#!/usr/bin/env bash
cat "$STUB_EVID/vram_${2}x${3}_t${4}.json"; exit "$(cat "$STUB_EVID/vram_${2}x${3}_t${4}.rc")"
EOF
cat > "$B/cuobjdump" <<'EOF'
#!/usr/bin/env bash
case "$1" in -res-usage) k=resusage ;; -lptx) k=ptx ;; -lelf) k=elf ;; esac
cat "$STUB_EVID/${k}_$(basename "$2").txt"
EOF
printf '#!/usr/bin/env bash\nexit 0\n' > "$B/nvcc"; printf '#!/usr/bin/env bash\nexit 0\n' > "$B/cmake"
cat > "$R/tests/m1b_nl/release_audit.py" <<'EOF'
import os, shutil, sys
E = os.environ["STUB_EVID"]; shutil.copy(os.path.join(E, "release_dso.json"), sys.argv[3])
sys.exit(int(open(os.path.join(E, "release_dso.rc")).read()))
EOF
cat > "$R/tests/m1b_nl/build_oracles.sh" <<'EOF'
#!/usr/bin/env bash
mkdir -p "$1/serial" "$1/inst"; echo serial > "$1/serial/swan.exe"; echo inst > "$1/inst/swan.exe"
chmod +x "$1/serial/swan.exe" "$1/inst/swan.exe"; cp "$STUB_EVID"/{serial,inst}.fingerprint "$1/"
EOF
cat > "$R/tests/m1b_nl/mkfixtures.sh" <<'EOF'
#!/usr/bin/env bash
mkdir -p "$3"; cp "$STUB_EVID/$2.parity.txt" "$3/parity.txt"
EOF
cat > "$R/tests/m1b_nl/proddiff.py" <<'EOF'
import os, re, sys
E = os.environ["STUB_EVID"]; case = re.search(r"/work_([^/]+)/", sys.argv[1]).group(1)
b = os.path.basename(sys.argv[1]).split(".")[1]; n = "%s.proddiff.%s" % (case, b)
sys.stdout.write(open(os.path.join(E, n + ".json")).read()); sys.exit(int(open(os.path.join(E, n + ".rc")).read()))
EOF
cat > "$R/tests/m1a/run_host.sh" <<'EOF'
#!/usr/bin/env bash
mkdir -p "$3"; d="$(basename "$3")"
if [[ "$d" == rel_* ]]; then
  root="$(cd "$(dirname "$0")/../.." && pwd)"; h="$(git -C "$root" rev-parse HEAD)"
  sed -E "s/\"libswg\":\"[0-9a-f]+\"/\"libswg\":\"${h:0:12}\"/" "$STUB_EVID/$2.release.${d#rel_}.run.jsonl" > "$3/swg_run.jsonl"
fi
EOF
cat > "$R/tests/m1a/cmp_run.py" <<'EOF'
import os, shutil, sys
E = os.environ["STUB_EVID"]; j = sys.argv[sys.argv.index("--json") + 1]; n = os.path.basename(j)[:-len(".cmp.json")]
shutil.copy(os.path.join(E, n + ".cmp.json"), j); sys.exit(int(open(os.path.join(E, n + ".cmprc")).read()))
EOF
chmod +x "$R"/scripts/*.sh "$R"/tests/m1b_nl/*.sh "$R"/tests/m1a/*.sh "$B"/*
for p in cpu/nl_v0 cpu/nl_v0_prod cuda/nl_v0 cuda/nl_v0_prod cpu-asan/nl_v0; do
  mkdir -p "$R/build/$(dirname "$p")"; cp "$B/nl_v0_stub" "$R/build/$p"; done
cp "$B/nl_vram_stub" "$R/build/cuda/nl_vram"
for p in cpu cuda cpu-asan; do : > "$R/build/$p/build.ninja"; done
mkdir -p "$R/build/cpu/host"; : > "$R/build/cpu/host/swangpu"
echo strict > "$R/build/cuda/libswg_host.so"; echo prod > "$R/build/cuda/libswg_host_prod.so"
printf 'build/\n' > "$R/.gitignore"
git -C "$R" init -q; git -C "$R" add -A
git -C "$R" -c user.name=stub -c user.email=stub@localhost commit -qm "stub world"

# ---- the three runs ----
export STUB_EVID="$EVID" STUB_FAIL_ONCE="$TMP/fail_once"
OUT="$TMP/data/gate"; S="$OUT/steps"; LOG="$OUT/gate.log"
gate() {  # <run> -> sets RC_<run>, VERDICT_<run>, LOG_<run> (this run's log lines)
  local n0=0 rc=0; [[ -f "$LOG" ]] && n0=$(wc -l < "$LOG")
  "$R/scripts/gate_m1b_nl.sh" "$OUT" > "$TMP/run$1.out" 2>&1 || rc=$?
  printf -v "RC_$1" '%s' "$rc"
  printf -v "VERDICT_$1" '%s' "$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["verdict"])' "$OUT/gate.json" 2>/dev/null || echo none)"
  printf -v "LOG_$1" '%s' "$(tail -n +"$((n0 + 1))" "$LOG" 2>/dev/null || true)"
}
skipped() { grep -Eq "\] $2: .*skipped" <<< "$1"; }
CHECKS=(); BAD=0
check() { if eval "$2"; then CHECKS+=("PASS $1"); else CHECKS+=("FAIL $1"); BAD=$((BAD + 1)); fi; }

gate 1
check "run1 (cuda.levels rc 124): no m1b_nl_triad.done" '[[ ! -e "$S/m1b_nl_triad.done" ]]'
check "run1: m1b_nl_triad_lta.done written" '[[ -s "$S/m1b_nl_triad_lta.done" ]]'
check "run1: gate verdict FAIL (rc!=0)" '[[ "$RC_1" != 0 && "$VERDICT_1" == FAIL ]]'
gate 2
DEC2=rerun; skipped "$LOG_2" m1b_nl_triad && DEC2=skipped
check "run2 (same binding): m1b_nl_triad re-run, not skipped" '[[ "$DEC2" == rerun ]]'
check "run2: m1b_nl_triad.done written after the passing re-run" '[[ -s "$S/m1b_nl_triad.done" ]]'
check "run2: m1b_nl_triad_lta skipped (passing evidence + binding)" 'skipped "$LOG_2" m1b_nl_triad_lta'
check "run2: gate verdict PASS" '[[ "$RC_2" == 0 && "$VERDICT_2" == PASS ]]'
echo 124 > "$S/m1b_nl_triad_lta.cuda.levels.rc"   # saved evidence now failing, valid lta.done kept
gate 3
check "run3 (valid .done, failing saved evidence): lta re-run, not skipped" '! skipped "$LOG_3" m1b_nl_triad_lta'
check "run3: m1b_nl_triad skipped" 'skipped "$LOG_3" m1b_nl_triad'
check "run3: gate verdict PASS" '[[ "$RC_3" == 0 && "$VERDICT_3" == PASS ]]'
sed -i '0,/"seconds":/s//"seconds":1e309,"seconds":/' "$S/m1b_nl_triad.cuda.levels.json"   # duplicate member, valid .done
grep -q '"seconds":1e309,"seconds":' "$S/m1b_nl_triad.cuda.levels.json"
gate 4
check "run4 (valid .done, duplicate 1e309 member in saved evidence): m1b_nl_triad re-run, not skipped" '! skipped "$LOG_4" m1b_nl_triad'
check "run4: gate verdict PASS" '[[ "$RC_4" == 0 && "$VERDICT_4" == PASS ]]'
echo 124 > "$S/m1b_nl_triad_lta.cuda.levels.rc"   # force the lta re-run; its fresh cpu.levels gets a duplicate member
export STUB_DUP_ONCE="$TMP/dup_once"
gate 5
check "run5 (fresh lta evidence with duplicate nested 1e309): producer emitted the duplicate" '[[ -e "$STUB_DUP_ONCE" ]]'
check "run5: no m1b_nl_triad_lta.done (marker writer refuses)" '[[ ! -e "$S/m1b_nl_triad_lta.done" ]]'
check "run5: gate verdict FAIL (rc!=0)" '[[ "$RC_5" != 0 && "$VERDICT_5" == FAIL ]]'
gate 6
check "run6 (same binding): lta re-run, not skipped" '! skipped "$LOG_6" m1b_nl_triad_lta'
check "run6: gate verdict PASS" '[[ "$RC_6" == 0 && "$VERDICT_6" == PASS ]]'

printf '%s\n' "${CHECKS[@]}"
echo "RESULT $([[ $BAD == 0 ]] && echo OK || echo NOT-OK) ($BAD failed checks; code under test: ${REV:-worktree})"
if [[ -n "$JOUT" ]]; then
  python3 - "$JOUT" "${REV:-worktree}" "$DEC2" "$BAD" "${CHECKS[@]}" <<'EOF'
import json, sys
j, rev, dec2, bad, checks = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5:]
json.dump({"code": rev, "resume_decision_after_saved_failed_case": "skipped" if dec2 == "skipped" else "rerun",
           "checks": checks, "failed_checks": bad, "ok": bad == 0}, open(j, "w"), indent=1)
EOF
fi
[[ $BAD == 0 ]]
