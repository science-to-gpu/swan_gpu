#!/usr/bin/env bash
# RTX 5090 Checkpoint 2 kit stager (lane m2-cp2-hooks): one command that stages + checksums every static input of
# scripts/cp2_sm120.sh, deterministically, from THIS checkout and the pinned serial oracle.  Runs on the CPU only.
#
#   scripts/cp2_stage_kit.sh --out <kit_dir> [--build <cuda_build>] [--coastal] [--no-p4] [--dry-run]
#
#   --out DIR     new kit directory under $SWG_DATA/ or /tmp/swg_* (must not exist; staged in DIR.partial, renamed at the end)
#   --build DIR   build tree with val/host/swangpu (capsule capture, SWG_BACKEND=cpu), tests/perf/bench_speed (strict CPU-backend
#                 CRC of the opt-in deck), swg-replay (capsule verify) and host/swangpu (P4 capsules; --coastal) (default build/cuda)
#   --coastal     also stage coastal_work/ (tests/batch/profiles.py prep, CPU): the P4 fallback (scores INCOMPLETE at best)
#   --no-p4       skip inverse_profiles/ (P4 is then receipted blocked unless the kit gets a legacy inverse launcher)
#   --dry-run     print every step, its command and the prerequisite census; create and run nothing
#
# Kit (docs/measurements/RTX5090_CP2_RUNBOOK.md §2):
#   serial/{haringvliet01,canairy_parent,canairy_nest}/  scripts/run_case.sh <case> serial (refused unless the serial oracle
#                                                       fingerprint == cmake/oracle_pin.txt == cp2_manifest.json pin bbd80445…)
#   sordup.swgc                 dispatch-1 capsule of m1a_harin_sordup (P2 DRAM rows), swg-replay --verify
#   optin.swgc                  dispatch-1 capsule of m1a_refrac (SECTOR 80-130, 100 dirs, 41 freqs: legal deck whose strict cta
#                               transport tile requests > 48 KiB; refused unless the predicted request is in (49152, 101376])
#   optin.expected.json         strict CPU-backend all-slot CRC of optin.swgc (bench_speed --backend cpu, iters 3) + provenance
#   optin.bench_cpu.json        the raw bench_speed line it came from
#   v4-manifest.json            copy of tests/v4_prod/v4_manifest.json (P5 runs scripts/gate_v4_prod.sh --mode gpu built in)
#   inverse_profiles/{FIX-WD-5,TNF-MART-5}/{capsule.swgc,capsule_b.swgc,serial_ref.json}
#                               P4 built in (tests/perf/cp2_p4_runner.py stage, CPU, ~2-3 min on 4 CPUs): the merged
#                               m2-inverse-fullphys decks (base + bathymetry variant b), pinned serial SWAN 41.51 digests of
#                               AC2 (hotfile rows), 11 ROI fields + wet mask (BLOCK .mat), iterations, accuracy log;
#                               dispatch-entry capsules (host/swangpu SWG_BACKEND=cpu SWG_FALLBACK=none, swg-replay --verify);
#                               serial hotfiles / .mat / run directories deleted after their digests
#   coastal_work/               only with --coastal
#   kit_manifest.json           item census + per-stage readiness (cp2_score.py kit-manifest; P4 ready when both profiles
#                               validate: cp2_score.py p4-check)
#   SHA256SUMS                  every file, checked by scripts/cp2_sm120.sh before any stage
# Every JSON read / write goes through tests/perf/cp2_score.py (strict, atomic); this script never parses or emits JSON.
# Exit: 0 staged, 1 a staging step failed (DIR.partial kept for inspection), 2 usage / prerequisite refusal.
set -euo pipefail
export LC_ALL=C
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SCORE="$ROOT/tests/perf/cp2_score.py"
OUT=""; BUILD=""; COASTAL=0; DRY=0; P4=1
while [[ $# -gt 0 ]]; do
  case "$1" in
    --out) OUT="${2:-}"; shift 2 ;;
    --build) BUILD="${2:-}"; shift 2 ;;
    --coastal) COASTAL=1; shift ;;
    --no-p4) P4=0; shift ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) sed -n 2,38p "$0"; exit 0 ;;
    *) echo "[cp2-kit] unknown option $1" >&2; exit 2 ;;
  esac
done
source "$ROOT/scripts/host.sh"
PY="${SWG_PY:-python3}"
sc() { "$PY" -I "$SCORE" "$@"; }
note() { echo "[cp2-kit] $*"; }
[[ -n "$OUT" ]] || { echo "[cp2-kit] --out <kit_dir> is required" >&2; exit 2; }
case "$OUT" in "$SWG_DATA"/?*|/tmp/swg_?*) ;; *) echo "[cp2-kit] --out must be under $SWG_DATA/ or /tmp/swg_*" >&2; exit 2 ;; esac
[[ "$OUT" != *..* && "$OUT" != */ ]] || { echo "[cp2-kit] --out must not contain .. or end in /" >&2; exit 2; }
[[ ! -e "$OUT" ]] || { echo "[cp2-kit] $OUT exists: a kit is staged once into a fresh directory" >&2; exit 2; }
P="$OUT.partial"
[[ ! -e "$P" ]] || { echo "[cp2-kit] $P exists (an interrupted staging): inspect it and remove it by exact path first" >&2; exit 2; }
BUILD="${BUILD:-$ROOT/build/cuda}"
[[ ! -d "$BUILD" ]] || BUILD="$(cd "$BUILD" && pwd)"   # absolute: the steps run from other directories
SHA="$(git -C "$ROOT" rev-parse HEAD)"
FP="${CP2_SERIAL_FINGERPRINT:-$ROOT/oracle/build/serial.fingerprint}"
CASES="haringvliet01 canairy_parent canairy_nest"
CPUS="${SWG_CPUS}"
VALHOST="$BUILD/val/host/swangpu"; BENCH="$BUILD/tests/perf/bench_speed"; REPLAY="$BUILD/swg-replay"; RELHOST="$BUILD/host/swangpu"
P3ITERS="$(sc get P3 iters)"   # the P3 runs use --iters from cp2_manifest.json (expected CRC must match them)

if [[ "$DRY" == 1 ]]; then
  echo "DRYRUN commit=$SHA out=$OUT partial=$P build=$BUILD coastal=$COASTAL p4=$P4 cpus=$CPUS"
  for f in "$FP" "$ROOT/oracle/build/serial/swan.exe" "$VALHOST" "$BENCH" "$REPLAY"; do
    [[ -e "$f" ]] && echo "PREREQ present $f" || echo "PREREQ MISSING $f"
  done
  [[ "$COASTAL" == 1 || "$P4" == 1 ]] && { [[ -x "$RELHOST" ]] && echo "PREREQ present $RELHOST" || echo "PREREQ MISSING $RELHOST"; }
  echo "STEP pin $PY -I tests/perf/cp2_score.py serial-pin-check $FP (exe_sha256 == cmake/oracle_pin.txt == manifest; else refuse)"
  for c in $CASES; do echo "STEP serial scripts/run_case.sh $c serial $P/serial/$c"; done
  echo "STEP capsule SWG_BACKEND=cpu SWG_ADMIT=none SWG_CAPSULE=$P/.cap/sordup SWG_CAPSULE_MAX=1 tests/m1a/run_host.sh $VALHOST m1a_harin_sordup -> sordup.swgc"
  echo "STEP capsule SWG_BACKEND=cpu SWG_ADMIT=none SWG_CAPSULE=$P/.cap/optin SWG_CAPSULE_MAX=1 tests/m1a/run_host.sh $VALHOST m1a_refrac -> optin.swgc"
  echo "STEP verify $REPLAY --verify sordup.swgc optin.swgc"
  echo "STEP expected $BENCH --backend cpu --capsule optin.swgc --executor levels --mapping cta --iters $P3ITERS -> optin.bench_cpu.json -> cp2_score.py optin-expected -> optin.expected.json"
  echo "STEP copy tests/v4_prod/v4_manifest.json -> v4-manifest.json"
  [[ "$P4" == 1 ]] && echo "STEP p4 $PY -I tests/perf/cp2_p4_runner.py stage $P --swangpu $RELHOST --replay $REPLAY (FIX-WD-5, TNF-MART-5: pinned serial + capsules -> inverse_profiles/<p>/{capsule.swgc,capsule_b.swgc,serial_ref.json})"
  [[ "$COASTAL" == 1 ]] && echo "STEP coastal $PY tests/batch/profiles.py prep $P/coastal_work $RELHOST"
  echo "STEP manifest cp2_score.py kit-manifest $P --commit $SHA --json $P/kit_manifest.json"
  echo "STEP sums SHA256SUMS over every file; mv $P $OUT"
  exit 0
fi

# ------------------------------------------------------------------------------------------------ prerequisites
for f in "$VALHOST" "$BENCH"; do [[ -x "$f" ]] || { echo "[cp2-kit] missing $f (scripts/build.sh cuda, or --build)" >&2; exit 2; }; done
[[ "$COASTAL" == 0 || -x "$RELHOST" ]] || { echo "[cp2-kit] --coastal needs $RELHOST" >&2; exit 2; }
[[ "$P4" == 0 || ( -x "$RELHOST" && -x "$REPLAY" ) ]] || { echo "[cp2-kit] P4 staging needs $RELHOST and $REPLAY (or --no-p4)" >&2; exit 2; }
if [[ ! -x "$ROOT/oracle/build/serial/swan.exe" && -z "${CP2_SERIAL_FINGERPRINT:-}" ]]; then
  note "building the serial oracle (scripts/build_oracle.sh serial)"
  "$ROOT/scripts/build_oracle.sh" serial > /dev/null || { echo "[cp2-kit] build_oracle.sh serial failed" >&2; exit 2; }
fi
sc serial-pin-check "$FP" || { echo "[cp2-kit] refused: the serial oracle is not the pinned reference (see above)" >&2; exit 2; }
[[ -x "$ROOT/oracle/build/serial/swan.exe" ]] || { echo "[cp2-kit] no oracle/build/serial/swan.exe" >&2; exit 2; }

mkdir -p "$P/serial" "$P/.cap"
step() { local n=$1; shift; note "$n"; "$@" || { echo "[cp2-kit] step '$n' failed; $P kept for inspection" >&2; exit 1; }; }
rm_run() {   # delete a capture run directory by exact path (files at depth 1, then rmdir)
  local d=$1
  case "$d" in "$P"/.run_*) ;; *) echo "[cp2-kit] refusing to delete $d" >&2; return 1 ;; esac
  [[ -d "$d" ]] || return 0
  find "$d" -mindepth 1 -maxdepth 1 -type f -delete
  rmdir "$d"
}
capture() {  # capture <case> <name>: dispatch-1 capsule of <case> from the strict validation host on the CPU backend
  local c=$1 n=$2 d="$P/.run_$2"
  SWG_BACKEND=cpu SWG_ADMIT=none SWG_CAPSULE="$P/.cap/$n" SWG_CAPSULE_MAX=1 "$ROOT/tests/m1a/run_host.sh" "$VALHOST" "$c" "$d" \
    > "$P/.cap/$n.log" 2>&1 || { tail -5 "$P/.cap/$n.log" >&2; return 1; }
  rm_run "$d"
  [[ -s "$P/.cap/$n.0001.swgc" ]] || { echo "[cp2-kit] $c: no capsule $P/.cap/$n.0001.swgc" >&2; return 1; }
  mv -- "$P/.cap/$n.0001.swgc" "$P/$n.swgc"
  if [[ -x "$REPLAY" ]]; then "$REPLAY" --verify "$P/$n.swgc" > "$P/.cap/$n.verify.log" 2>&1 || { cat "$P/.cap/$n.verify.log" >&2; return 1; }; fi
}

# ------------------------------------------------------------------------------------------------ staging
for c in $CASES; do
  step "serial $c (pinned oracle, CPUs $CPUS)" "$ROOT/scripts/run_case.sh" "$c" serial "$P/serial/$c"
done
step "capsule sordup.swgc (m1a_harin_sordup)" capture m1a_harin_sordup sordup
step "capsule optin.swgc (m1a_refrac)" capture m1a_refrac optin
step "strict CPU-backend CRC of optin.swgc" bash -c 'nice -n 19 taskset -c "$1" "$2" --backend cpu --capsule "$3" --executor levels --mapping cta --iters "$4" > "$5"' \
  _ "$CPUS" "$BENCH" "$P/optin.swgc" "$P3ITERS" "$P/optin.bench_cpu.json"
step "optin.expected.json (legal > 48 KiB deck check)" sc optin-expected "$P/optin.bench_cpu.json" "$P/optin.swgc" --json "$P/optin.expected.json"
step "v4-manifest.json" cp -- "$ROOT/tests/v4_prod/v4_manifest.json" "$P/v4-manifest.json"
if [[ "$P4" == 1 ]]; then
  step "inverse_profiles (FIX-WD-5, TNF-MART-5: pinned serial + capsules, CPUs $CPUS)" bash -c \
    '"$1" -I "$2" stage "$3" --swangpu "$4" --replay "$5" > "$6" 2>&1 || { tail -n 5 "$6" >&2; exit 1; }' \
    _ "$PY" "$ROOT/tests/perf/cp2_p4_runner.py" "$P" "$RELHOST" "$REPLAY" "$P/.cap/p4_stage.log"
  for pr in FIX-WD-5 TNF-MART-5; do step "p4-check $pr" sc p4-check "$P" "$pr"; done
fi
if [[ "$COASTAL" == 1 ]]; then
  step "coastal_work (profiles.py prep, CPU)" bash -c 'nice -n 19 taskset -c "$1" "$2" "$3" prep "$4" "$5" > "$6" 2>&1' \
    _ "$CPUS" "$PY" "$ROOT/tests/batch/profiles.py" "$P/coastal_work" "$RELHOST" "$P/.cap/coastal_prep.log"
fi
# capture logs are provenance, not kit inputs: drop the scratch directory by exact path
find "$P/.cap" -mindepth 1 -maxdepth 1 -type f -delete; rmdir "$P/.cap"
step "kit_manifest.json" sc kit-manifest "$P" --commit "$SHA" --json "$P/kit_manifest.json"
# sums computed BEFORE any file is created in the kit (a redirect into $P would list its own temp file)
SUMS="$(cd "$P" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum)"
printf '%s\n' "$SUMS" > "$P/SHA256SUMS"
(cd "$P" && sha256sum --quiet -c SHA256SUMS) || { echo "[cp2-kit] SHA256SUMS self-check failed; $P kept" >&2; exit 1; }
mv -- "$P" "$OUT"
note "kit staged: $OUT ($(du -sh "$OUT" | cut -f1), $(wc -l < "$OUT/SHA256SUMS") files, commit ${SHA:0:12})"
note "next: rsync -a $OUT/ <sm120-host>:\$SWG_DATA/cp2-kit/ ; there: scripts/cp2_sm120.sh --dry-run --kit \$SWG_DATA/cp2-kit"
