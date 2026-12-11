#!/usr/bin/env bash
# RTX 5090 Checkpoint 2 (sm_120) — one-command, restartable runner (lanes m2-cp2-kit, m2-cp2-hooks; roadmap_review2_astra.md §P1).
#
#   scripts/cp2_sm120.sh --kit <dir> [--out <dir>] [--stages P0,P1,...] [--resume] [--dry-run] [--reuse-build]
#
#   --kit DIR      staged inputs from scripts/cp2_stage_kit.sh (docs/measurements/RTX5090_CP2_RUNBOOK.md §2): serial/<case>/,
#                  sordup.swgc, optin.swgc, optin.expected.json, v4-manifest.json, inverse_profiles/{FIX-WD-5,TNF-MART-5}/
#                  (P4), kit_manifest.json, SHA256SUMS; optional inverse (legacy P4 launcher), coastal_work/ (P4 fallback),
#                  v4-prod (legacy P5 runner), bin/bench_speed, bin/batch_fp_tool_val, bin/batch_fp_tool (driver fallbacks)
#   Built-in hooks: P2/P3 drive the freshly built build/cuda/tests/perf/bench_speed (--profile-iter 2 = cudaProfilerStart/Stop
#                  around steady iteration 2; --smem-cap 49152), $KIT/bin/<driver> only when the build has none; P4 runs
#                  tests/perf/cp2_p4_runner.py on build/cuda/batch_fp_tool_val under SWG_ADMIT=implemented (sm_120 is not a
#                  validated arch: the release batch_fp_tool must refuse the deck, R2 / E40, and the runner proves it; full-physics
#                  FullPhysEngine: FIX-WD-5 B=64, TNF-MART-5 B=100, serial parity + cold finalists; host-RAM waves sized from the
#                  tool's own host_bytes_per_slot / host_bytes_fixed, cap override CP2_P4_HOST_RAM_BYTES); P5 runs
#                  scripts/gate_v4_prod.sh --mode gpu --bin build/cuda (work root $SWG_DATA/cp2/v4-gate, CPU chain prewarmed
#                  off-slot) unless the kit carries a legacy v4-prod runner.
#   --out DIR      fresh result directory under $SWG_DATA or /tmp/swg_cp2_* (default $SWG_DATA/cp2/<utc>-<sha12>)
#   --stages LIST  subset of P0..P5 (default all six, in order)
#   --resume       keep every stage whose receipt passes `cp2_score.py receipt-ok` (strict JSON, this commit + manifest,
#                  measured on this card, done, scores PASS); re-run the others (blocked / INCOMPLETE / FAIL too)
#   --dry-run      print environment, preflight, every stage command with its timeout, receipts and pruning; run nothing
#   --reuse-build  P0 keeps build/cuda when build_time.json names HEAD and CMakeCache targets 120-real (else clean build)
#
# Every stage writes raw evidence to $OUT/<stage>/, then `tests/perf/cp2_score.py receipt` writes
# $OUT/receipts/<stage>.json atomically (tmp + fsync + rename).  Stage scratch (run directories, ncu reports) is deleted
# by exact path right after its receipt.  At the end `cp2_score.py score --write` writes the deterministic
# $OUT/summary.json and SHA256SUMS; ONLY a PASS over all six stages is sealed read-only and packed into $OUT.tar.gz
# (≤ 20 MB) — INCOMPLETE / FAIL bundles stay writable so `--resume --out $OUT` can finish them.
# Every JSON read / write goes through tests/perf/cp2_score.py (strict parse, allow_nan=False, atomic tmp + rename):
# this script never parses or emits JSON itself.
# A missing kit prerequisite never fakes a result: the stage is receipted "blocked" and the bundle scores INCOMPLETE.
# Budgets, timeouts, the P0 artifact census and predicates come from tests/perf/cp2_manifest.json (single source).
# Exit: 0 PASS, 1 FAIL, 3 INCOMPLETE, 2 usage / environment refusal.
set -euo pipefail
export LC_ALL=C
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MANIFEST="$ROOT/tests/perf/cp2_manifest.json"
SCORE="$ROOT/tests/perf/cp2_score.py"
ALL_STAGES="P0 P1 P2 P3 P4 P5"

KIT="${KIT:-}"; OUT=""; STAGES="$ALL_STAGES"; RESUME=0; DRY=0; REUSE_BUILD=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --kit) KIT="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --stages) STAGES="${2//,/ }"; shift 2 ;;
    --resume) RESUME=1; shift ;;
    --dry-run) DRY=1; shift ;;
    --reuse-build) REUSE_BUILD=1; shift ;;
    -h|--help) sed -n 2,30p "$0"; exit 0 ;;
    *) echo "[cp2] unknown option $1" >&2; exit 2 ;;
  esac
done
for s in $STAGES; do [[ " $ALL_STAGES " == *" $s "* ]] || { echo "[cp2] unknown stage $s" >&2; exit 2; }; done

# Pre-registered environment: before host.sh so its defaults (SWG_CUDA_ARCH=61 on dev-host) do not apply.
export CUDA_DISABLE_PTX_JIT=1
export SWG_CUDA_ARCH=120
source "$ROOT/scripts/host.sh"
[[ "$CMAKE_CUDA_ARCHITECTURES" == "120-real" ]] || { echo "[cp2] CMAKE_CUDA_ARCHITECTURES=$CMAKE_CUDA_ARCHITECTURES" >&2; exit 2; }
PY="${SWG_PY:-python3}"
BIN="$ROOT/build/cuda"
SHA="$(git -C "$ROOT" rev-parse HEAD)"
MSHA="$(sha256sum "$MANIFEST" | cut -d' ' -f1)"
[[ -n "$OUT" ]] || OUT="$SWG_DATA/cp2/$(date -u +%Y%m%dT%H%M%SZ)-${SHA:0:12}"
case "$OUT" in "$SWG_DATA"/cp2/*|/tmp/swg_cp2_*) ;; *) echo "[cp2] --out must be under $SWG_DATA/cp2/ or /tmp/swg_cp2_*" >&2; exit 2 ;; esac
[[ "$OUT" != *..* ]] || { echo "[cp2] --out must not contain .." >&2; exit 2; }

sc() { "$PY" -I "$SCORE" "$@"; }        # strict JSON / manifest helper (cp2_score.py)
mf() { sc get "$@"; }                    # mf <stage> budget_s | mf <stage> <command> timeout_s | mf <top-level key>
jw() { sc json-write "$@"; }             # jw <file> key=type:value ... (strict, atomic tmp + fsync + rename)
gpu() { local t=$1; shift; "$ROOT/scripts/gpu_run.sh" --label cp2 --timeout "$t" --wait 120 -- nice -n 19 taskset -c "$SWG_CPUS_TIMING" "$@"; }
note() { echo "[cp2] $*"; }
V4ROOT="${CP2_V4_ROOT:-$SWG_DATA/cp2/v4-gate}"   # gate_v4_prod.sh work root (SWG_GATE_ROOT=$V4ROOT/gate): fixed, so the
                                                 # off-slot --cpu-only prewarm of this commit is resumed in the slot

# ------------------------------------------------------------------------------------------------ dry run
if [[ "$DRY" == 1 ]]; then
  echo "DRYRUN commit=$SHA manifest_sha256=$MSHA out=$OUT kit=${KIT:-<unset>}"
  echo "ENV CUDA_DISABLE_PTX_JIT=$CUDA_DISABLE_PTX_JIT"
  echo "ENV SWG_CUDA_ARCH=$SWG_CUDA_ARCH"
  echo "ENV CMAKE_CUDA_ARCHITECTURES=$CMAKE_CUDA_ARCHITECTURES"
  echo "PREFLIGHT git clean tree; nvidia-smi compute_cap=12.0 name~RTX 5090, util/vram/compute-apps idle (manifest idle_preflight); disk free >= ${SWG_DISK_FREE_MIN_GB} GiB"
  for s in $STAGES; do
    echo "STAGE $s budget_s=$(mf "$s" budget_s)"
    sc dry-lines "$s"
    echo "RECEIPT $s $OUT/receipts/$s.json (atomic tmp+fsync+rename; --resume keeps it only if cp2_score.py receipt-ok: strict, commit $SHA, manifest, measured arch, done, PASS)"
    echo "PRUNE $s exact-path scratch of $OUT/$s after the receipt"
  done
  echo "SCORE $PY -I tests/perf/cp2_score.py score $OUT --commit $SHA --write -> $OUT/summary.json"
  echo "SEAL SHA256SUMS; only a PASS over all six stages: chmod a-w + $OUT.tar.gz (<= $(mf bundle_max_bytes) bytes); INCOMPLETE/FAIL stay writable for --resume"
  if [[ -n "$KIT" ]]; then
    for f in SHA256SUMS kit_manifest.json serial sordup.swgc optin.swgc optin.expected.json v4-manifest.json; do
      [[ -e "$KIT/$f" ]] && echo "KIT present $f" || echo "KIT MISSING $f (dependent stage will be receipted blocked)"
    done
    for f in inverse coastal_work v4-prod bin/bench_speed bin/batch_fp_tool_val bin/batch_fp_tool; do
      [[ -e "$KIT/$f" ]] && echo "KIT present $f (optional)" || echo "KIT absent $f (optional)"
    done
    echo "P4 mode $(sc p4-mode "$KIT") (legacy kit/inverse > built-in kit/inverse_profiles > coastal_work)"
    while read -r pr b; do
      if sc p4-check "$KIT" "$pr" > /dev/null 2>&1; then echo "KIT present inverse_profiles/$pr (valid: B=$b)"
      else echo "KIT MISSING inverse_profiles/$pr (built-in P4 will be receipted blocked)"; fi
    done <<< "$(sc p4-runs)"
  fi
  for d in bench_speed bench_speed_prod; do
    if [[ -x "$BIN/tests/perf/$d" ]]; then echo "DRIVER $d build/cuda/tests/perf/$d (built-in --profile-iter / --smem-cap)"
    else echo "DRIVER $d not built yet (P0 builds it; else \$KIT/bin/$d)"; fi
  done
  for d in batch_fp_tool_val batch_fp_tool; do
    if [[ -x "$BIN/$d" ]]; then echo "DRIVER $d build/cuda/$d (built-in P4: tests/perf/cp2_p4_runner.py; _val = solve tool, release = negative probe)"
    else echo "DRIVER $d not built yet (P0 builds it; else \$KIT/bin/$d)"; fi
  done
  while read -r pr b; do
    echo "P4 RUN $pr B=$b: SWG_ADMIT=implemented SWG_FALLBACK=none SWG_BACKEND=cuda $PY -I tests/perf/cp2_p4_runner.py run --profile $pr --batch $b --kit \$KIT --tool <batch_fp_tool_val> --tool-kind val --release-tool <batch_fp_tool> --json $OUT/P4/$pr.json --work $OUT/P4/$pr.work${CP2_P4_HOST_RAM_BYTES:+ --host-ram-cap $CP2_P4_HOST_RAM_BYTES} (timeout $(mf P4 "$pr" timeout_s) s)"
  done <<< "$(sc p4-runs)"
  if [[ -n "$KIT" && -x "$KIT/v4-prod" ]]; then echo "V4 P5 legacy kit runner $KIT/v4-prod"
  else
    echo "V4 P5 built-in: SWG_GATE_ROOT=$V4ROOT/gate scripts/gate_v4_prod.sh --mode gpu --bin $BIN"
    if sc v4-prewarm-ok "$V4ROOT/gate/${SHA:0:12}" --commit "$SHA" > /dev/null 2>&1; then echo "V4 P5 CPU chain prewarmed for ${SHA:0:12}"
    else echo "V4 P5 CPU chain NOT prewarmed for ${SHA:0:12}: P5 will be receipted blocked (runbook §2.4)"; fi
  fi
  exit 0
fi

# ------------------------------------------------------------------------------------------------ preflight
[[ -n "$KIT" && -d "$KIT" ]] || { echo "[cp2] --kit <dir> is required (runbook §2)" >&2; exit 2; }
KIT="$(cd "$KIT" && pwd)"
[[ -z "$(git -C "$ROOT" status --porcelain --untracked-files=no)" ]] || { echo "[cp2] tracked files modified: results must come from an immutable commit" >&2; exit 2; }
if [[ -e "$OUT" && "$RESUME" != 1 ]]; then echo "[cp2] $OUT exists: use a fresh --out or --resume" >&2; exit 2; fi
if [[ -e "$OUT/summary.json" && ! -w "$OUT/summary.json" ]]; then echo "[cp2] $OUT is sealed (immutable bundle); use a fresh --out" >&2; exit 2; fi
mkdir -p "$OUT/receipts"
free_gb=$(df -P -BG "$SWG_DATA" | awk 'NR==2{gsub("G","",$4); print $4}')
(( free_gb >= SWG_DISK_FREE_MIN_GB )) || { echo "[cp2] only ${free_gb} GiB free on $SWG_DATA (< ${SWG_DISK_FREE_MIN_GB})" >&2; exit 2; }
if [[ -f "$KIT/SHA256SUMS" ]]; then
  (cd "$KIT" && sha256sum --quiet -c SHA256SUMS) > "$OUT/kit_sha256.txt" 2>&1 || { echo "[cp2] kit SHA256SUMS check failed (see $OUT/kit_sha256.txt)" >&2; exit 2; }
  cp "$KIT/SHA256SUMS" "$OUT/kit_SHA256SUMS"
else
  echo "[cp2] WARNING: kit has no SHA256SUMS; receipts record the kit unverified" | tee "$OUT/kit_sha256.txt"
fi

# Idle-device preflight (also yields the measured architecture every receipt is bound to).
gpu 30 nvidia-smi --query-gpu=name,compute_cap,utilization.gpu,memory.used,memory.total,driver_version --format=csv,noheader,nounits > "$OUT/device.csv"
gpu 30 nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits > "$OUT/compute_apps.csv" || true
gpu 30 nvidia-smi -q > "$OUT/device.txt" 2>&1 || true
sc preflight "$OUT"
ARCH="$(sc json-get "$OUT/device.json" arch)"

# ------------------------------------------------------------------------------------------------ stage plumbing
SDIR=""
run_cmd() {   # run_cmd <name> <cmd...>: run, record name/rc/wall in cmds.tsv; never aborts the stage script
  local name=$1; shift; local t0 t1 rc=0
  t0=$(date +%s.%N)
  "$@" || rc=$?
  t1=$(date +%s.%N)
  printf '%s\t%d\t%s\n' "$name" "$rc" "$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.3f", b-a}')" >> "$SDIR/cmds.tsv"
  return 0
}
last_rc() { awk -F'\t' -v n="$1" '$1==n{r=$2} END{print (r=="" ? 99 : r)}' "$SDIR/cmds.tsv" 2>/dev/null; }
blocked() { echo "$*" > "$SDIR/BLOCKED"; note "$(basename "$SDIR") blocked: $*"; }
rm_dir_files() {   # delete a scratch run directory by exact path (files at depth 1 only, then rmdir)
  local d=$1
  case "$d" in "$OUT"/P?/*) ;; *) echo "[cp2] refusing to prune $d" >&2; return 1 ;; esac
  [[ -d "$d" ]] || return 0
  find "$d" -mindepth 1 -maxdepth 1 -type f -delete
  rmdir "$d" 2>/dev/null || echo "[cp2] $d not empty after pruning files (kept)" >&2
}
driver() {   # driver <name> <record.json> [build-relative path]: echo the driver binary (fresh build first, kit fallback) and
             # record path/source/SHA-256 (default build path tests/perf/<name>: the bench drivers)
  local n=$1 rec=$2 rel=${3:-tests/perf/$1} p src
  if [[ -x "$BIN/$rel" ]]; then p="$BIN/$rel"; src=build
  elif [[ -x "$KIT/bin/$n" ]]; then p="$KIT/bin/$n"; src=kit
  else return 1; fi
  jw "$rec" "name=str:$n" "source=str:$src" "path=str:$p" "sha256=hex64:$(sha256sum "$p" | cut -d' ' -f1)" || return 1
  echo "$p"
}
receipt_ok() {   # strict receipt of this schema / stage / commit / manifest, measured on $ARCH, done, scoring PASS
  sc receipt-ok "$1" "$OUT" --commit "$SHA" --arch "$ARCH"
}

# ------------------------------------------------------------------------------------------------ P0
stage_P0() {
  local t; t=$(mf P0 build timeout_s)
  # cuobjdump first: a missing audit tool blocks the stage before a 20-min build
  local cuobj; cuobj="${CP2_CUOBJDUMP:-$(command -v cuobjdump || true)}"
  [[ -n "$cuobj" && -x "$cuobj" ]] || { blocked "cuobjdump not on PATH"; return; }
  local reuse=0
  if [[ "$REUSE_BUILD" == 1 && -f "$BIN/build_time.json" ]] && grep -q "\"commit\":\"${SHA:0:12}\"" "$BIN/build_time.json" \
     && grep -q '^CMAKE_CUDA_ARCHITECTURES:[A-Z]*=120-real$' "$BIN/CMakeCache.txt" 2>/dev/null; then reuse=1; fi
  if [[ "$reuse" == 1 ]]; then
    note "P0 reusing build/cuda (HEAD, 120-real)"; printf 'build\t0\t0.000\n' >> "$SDIR/cmds.tsv"
  else
    run_cmd build timeout "$t" "$ROOT/scripts/build.sh" cuda --clean > "$SDIR/build.log" 2>&1
  fi
  jw "$SDIR/build.json" "rc=int:$(last_rc build)" "cuda_arch=str:$SWG_CUDA_ARCH" \
    "reused=bool:$([[ $reuse == 1 ]] && echo true || echo false)" "cmake_cuda_architectures=str:$CMAKE_CUDA_ARCHITECTURES"
  # Census from the manifest (exact, deduplicated): CUDA-bearing DSOs / executables get the full native-cubin / zero-PTX /
  # zero-spill audit; the pure-host Fortran swangpu binaries only zero-PTX + present / executable; pure-C++ test DSOs
  # (tests/tmpl/libtest_dep_*.so) are never audited for cubins.  Every cuobjdump exit code is recorded (no `|| true`).
  local ta; ta=$(mf P0 cuobjdump_audit timeout_s)
  mkdir -p "$SDIR/audit"
  sc p0-artifacts cuda > "$SDIR/artifacts_cuda.txt"
  sc p0-artifacts host > "$SDIR/artifacts_host.txt"
  local a f ex lelf_rc lptx_rc res_rc audit_rc=0 t0 t1
  t0=$(date +%s.%N)
  while read -r a; do
    [[ -n "$a" ]] || continue
    f="$SDIR/audit/${a//\//__}"
    if [[ ! -f "$BIN/$a" ]]; then
      jw "$f.rc.json" exists=bool:false lelf_rc=int:127 lptx_rc=int:127 res_rc=int:127
      : > "$f.lelf"; : > "$f.lptx"; : > "$f.res"; audit_rc=1; continue
    fi
    lelf_rc=0; timeout "$ta" "$cuobj" -lelf "$BIN/$a" > "$f.lelf" 2>&1 || lelf_rc=$?
    lptx_rc=0; timeout "$ta" "$cuobj" -lptx "$BIN/$a" > "$f.lptx" 2>&1 || lptx_rc=$?
    res_rc=0; timeout "$ta" "$cuobj" -res-usage "$BIN/$a" > "$f.res" 2>&1 || res_rc=$?
    jw "$f.rc.json" exists=bool:true "lelf_rc=int:$lelf_rc" "lptx_rc=int:$lptx_rc" "res_rc=int:$res_rc"
    (( lelf_rc == 0 && lptx_rc == 0 && res_rc == 0 )) || audit_rc=1
  done < "$SDIR/artifacts_cuda.txt"
  while read -r a; do
    [[ -n "$a" ]] || continue
    f="$SDIR/audit/${a//\//__}"
    if [[ ! -f "$BIN/$a" ]]; then
      jw "$f.rc.json" exists=bool:false executable=bool:false lptx_rc=int:127; : > "$f.lptx"; audit_rc=1; continue
    fi
    ex=false; [[ -x "$BIN/$a" ]] && ex=true
    lptx_rc=0; timeout "$ta" "$cuobj" -lptx "$BIN/$a" > "$f.lptx" 2>&1 || lptx_rc=$?
    jw "$f.rc.json" exists=bool:true "executable=bool:$ex" "lptx_rc=int:$lptx_rc"
    # a host binary may make cuobjdump exit nonzero ONLY with "does not contain device code" (the scorer re-checks)
    if [[ "$ex" != true ]] || { (( lptx_rc != 0 )) && ! grep -q 'does not contain device code' "$f.lptx"; }; then audit_rc=1; fi
  done < "$SDIR/artifacts_host.txt"
  t1=$(date +%s.%N)
  printf 'cuobjdump_audit\t%d\t%s\n' "$audit_rc" "$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.3f", b-a}')" >> "$SDIR/cmds.tsv"
  # serial attestation: the kit's local serial runs must reproduce every reference output hash byte-for-byte
  if [[ -d "$KIT/serial" ]]; then
    run_cmd serial_attest "$PY" -I "$SCORE" serial-attest "$KIT/serial" haringvliet01 canairy_parent canairy_nest --json "$SDIR/serial_attest.json" > /dev/null
  else
    blocked "kit has no serial/ (run the 3 serial cases off-slot, runbook §2)"
  fi
}

# ------------------------------------------------------------------------------------------------ P1
stage_P1() {
  local exe="$BIN/val/host/swangpu" c
  [[ -x "$exe" ]] || { blocked "no $exe (run P0)"; return; }
  for c in haringvliet01 canairy_parent canairy_nest; do [[ -d "$KIT/serial/$c" ]] || { blocked "no kit serial/$c"; return; }; done
  export SWG_ADMIT=implemented SWG_FALLBACK=none SWG_BACKEND=cuda
  for c in haringvliet01 canairy_parent; do
    run_cmd "$c" gpu "$(mf P1 "$c" timeout_s)" "$ROOT/tests/m1a/run_host.sh" "$exe" "$c" "$SDIR/$c"
    run_cmd "cmp_$c" "$PY" "$ROOT/tests/m1a/cmp_run.py" "$KIT/serial/$c" "$SDIR/$c" --backend cuda --json "$SDIR/$c.cmp.json"
  done
  c=canairy_nest
  local nb=nestbnd_20260320_06 nd="$SDIR/canairy_nest"
  run_cmd stage_nest "$PY" "$ROOT/oracle/tools/caseman.py" stage "$c" "$nd"
  [[ -d "$nd" ]] || return 0
  if [[ -f "$SDIR/canairy_parent/$nb" ]]; then cp "$SDIR/canairy_parent/$nb" "$nd/$nb"; else rm -f "$nd/$nb"; fi
  jw "$SDIR/nest_feed.json" \
    "parent_sha256=hex64opt:$( [[ -f "$SDIR/canairy_parent/$nb" ]] && sha256sum "$SDIR/canairy_parent/$nb" | cut -d' ' -f1 )" \
    "nest_input_sha256=hex64opt:$( [[ -f "$nd/$nb" ]] && sha256sum "$nd/$nb" | cut -d' ' -f1 )"
  run_cmd "$c" gpu "$(mf P1 "$c" timeout_s)" bash -c 'cd "$1" && ulimit -c 0 && "$2" > console.log 2> stderr.txt && test -f norm_end' _ "$nd" "$exe"
  run_cmd "cmp_$c" "$PY" "$ROOT/tests/m1a/cmp_run.py" "$KIT/serial/$c" "$nd" --backend cuda --json "$SDIR/$c.cmp.json"
  unset SWG_ADMIT SWG_FALLBACK SWG_BACKEND
  if [[ -x "$BIN/m1pos_vram" ]]; then
    run_cmd r1_vram gpu "$(mf P1 r1_vram timeout_s)" "$BIN/m1pos_vram" --backend cuda --json "$SDIR/r1_vram.json"
  else
    printf 'r1_vram\t127\t0.000\n' >> "$SDIR/cmds.tsv"
  fi
}
prune_P1() { local c; for c in haringvliet01 canairy_parent canairy_nest; do rm_dir_files "$SDIR/$c"; done; }

# ------------------------------------------------------------------------------------------------ P2
stage_P2() {
  command -v ncu > /dev/null || { blocked "ncu (Nsight Compute) not on PATH"; return; }
  [[ -f "$KIT/sordup.swgc" ]] || { blocked "no kit sordup.swgc"; return; }
  local rows; rows="$(sc p2-rows)"
  local tcap timp tag drv b ex map sp exe its pit
  tcap=$(mf P2 capture timeout_s); timp=$(mf P2 import timeout_s); its=$(mf P2 iters); pit=$(mf P2 profile_iter)
  ncu --version > "$SDIR/ncu_version.txt" 2>&1 || true
  while read -r tag drv b ex map sp; do
    exe="$(driver "$drv" "$SDIR/$tag.driver.json")" || { blocked "no driver $drv (build/cuda/tests/perf/$drv from P0, or kit/bin/$drv)"; return; }
    local split=(); [[ "$sp" == 1 ]] && split=(--enable-ab-split)
    # E40a (L0275): CUDA 13.x ncu rejects --profile-from-start off under app-range replay ("Option profile-from-start is
    # not supported during range replay"); app-range already brackets the driver's cudaProfilerStart/Stop range.
    run_cmd "capture_$tag" gpu "$tcap" ncu --replay-mode app-range --cache-control none \
      --metrics dram__bytes_read.sum,dram__bytes_write.sum --export "$SDIR/$tag" -f \
      "$exe" --mode transport --capsule "$KIT/sordup.swgc" --executor "$ex" --mapping "$map" --layout freq \
      --batch "$b" --iters "$its" --profile-iter "$pit" "${split[@]}" > "$SDIR/$tag.log" 2>&1
    if grep -q 'ERR_NVGPUCTRPERM' "$SDIR/$tag.log"; then
      echo counters_unavailable > "$SDIR/$tag.status"   # rc kept; the receipt builder re-checks the log (Q unknown, INCOMPLETE)
      continue
    fi
    if [[ "$(last_rc "capture_$tag")" != 0 || ! -f "$SDIR/$tag.ncu-rep" ]]; then echo error > "$SDIR/$tag.status"; continue; fi
    run_cmd "import_$tag" gpu "$timp" ncu --import "$SDIR/$tag.ncu-rep" --page raw --csv --print-units base > "$SDIR/$tag.csv" 2> "$SDIR/$tag.import.err"
    [[ "$(last_rc "import_$tag")" == 0 ]] && echo ok > "$SDIR/$tag.status" || echo error > "$SDIR/$tag.status"
  done <<< "$rows"
}
prune_P2() { local f; for f in "$SDIR"/*.ncu-rep; do [[ -f "$f" ]] && rm -f -- "$f"; done; return 0; }

# ------------------------------------------------------------------------------------------------ P3
stage_P3() {
  [[ -f "$KIT/optin.swgc" ]] || { blocked "no kit optin.swgc (legal deck requesting > 48 KiB)"; return; }
  local bs; bs="$(driver bench_speed "$SDIR/driver.json")" || { blocked "no bench_speed (build/cuda/tests/perf or kit/bin)"; return; }
  local its; its=$(mf P3 iters)
  run_cmd optin gpu "$(mf P3 optin timeout_s)" "$bs" --capsule "$KIT/optin.swgc" --executor levels --mapping cta --iters "$its" > "$SDIR/optin.json" 2> "$SDIR/optin.err"
  run_cmd cap48 gpu "$(mf P3 cap48 timeout_s)" "$bs" --capsule "$KIT/optin.swgc" --executor levels --mapping cta --iters "$its" --smem-cap 49152 > "$SDIR/cap48.json" 2> "$SDIR/cap48.err"
}

# ------------------------------------------------------------------------------------------------ P4
stage_P4() {
  local mode pr b tool rel runs
  mode="$(sc p4-mode "$KIT")"; runs="$(sc p4-runs)"
  if [[ "$mode" == legacy ]]; then   # legacy kit launcher (lane m2-cp2-kit contract) wins when staged
    run_cmd FIX-WD-5 gpu "$(mf P4 FIX-WD-5 timeout_s)" "$KIT/inverse" FIX-WD-5 64 "$SDIR/FIX-WD-5.json" > "$SDIR/FIX-WD-5.log" 2>&1
    run_cmd TNF-MART-5 gpu "$(mf P4 TNF-MART-5 timeout_s)" "$KIT/inverse" TNF-MART-5 100 "$SDIR/TNF-MART-5.json" > "$SDIR/TNF-MART-5.log" 2>&1
  elif [[ "$mode" == builtin ]]; then
    # built-in: tests/perf/cp2_p4_runner.py drives batch_fp_tool (FullPhysEngine, full M1-POS physics) over the staged
    # inverse_profiles; every profile must validate first (strict serial_ref.json bound to its capsules and the serial pin)
    # sm_120 is not in SWG_VALIDATED_CUDA_ARCHS (E37): the release batch_fp_tool refuses every row there (R2, Merge #37), so
    # the solve runs on the validation tool under SWG_ADMIT=implemented (as P1's val/host/swangpu) and the runner proves the
    # release tool still refuses the same deck (release negative; a release admission on an unvalidated arch FAILS P4)
    tool="$(driver batch_fp_tool_val "$SDIR/driver.json" batch_fp_tool_val)" || {
      blocked "no batch_fp_tool_val (build/cuda/batch_fp_tool_val from P0, or kit/bin/batch_fp_tool_val)"; return; }
    rel="$(driver batch_fp_tool "$SDIR/release_driver.json" batch_fp_tool)" || {
      blocked "no release batch_fp_tool for the release-negative probe (build/cuda/batch_fp_tool or kit/bin/batch_fp_tool)"; return; }
    while read -r pr b; do
      sc p4-check "$KIT" "$pr" > "$SDIR/$pr.check.txt" 2>&1 || { blocked "kit inverse_profiles/$pr invalid: $(tail -n 1 "$SDIR/$pr.check.txt")"; return; }
    done <<< "$runs"
    while read -r pr b; do
      rm -f -- "$SDIR/$pr.json"   # never score a previous attempt's result
      run_cmd "$pr" gpu "$(mf P4 "$pr" timeout_s)" env SWG_ADMIT=implemented SWG_FALLBACK=none SWG_BACKEND=cuda \
        "$PY" -I "$ROOT/tests/perf/cp2_p4_runner.py" run --profile "$pr" --batch "$b" \
        --kit "$KIT" --tool "$tool" --tool-kind val --release-tool "$rel" --json "$SDIR/$pr.json" --work "$SDIR/$pr.work" \
        ${CP2_P4_HOST_RAM_BYTES:+--host-ram-cap "$CP2_P4_HOST_RAM_BYTES"} > "$SDIR/$pr.log" 2>&1
    done <<< "$runs"
  elif [[ -d "$KIT/coastal_work" && -f "$BIN/libswg_batch.so" ]]; then
    note "P4: no kit/inverse -> coastal synthetic fallback (real MART B100 stays [U]; stage scores INCOMPLETE at best)"
    # profiles.py run deletes each capsule when done: run on a hard-linked copy so the checksummed kit stays intact
    cp -al -- "$KIT/coastal_work" "$SDIR/coastal_work" 2> /dev/null || cp -a -- "$KIT/coastal_work" "$SDIR/coastal_work"
    run_cmd coastal gpu 500 env SWG_BATCH_LIB="$BIN/libswg_batch.so" SWG_ROI_LIB="$BIN/libswg_roi.so" \
      "$PY" "$ROOT/tests/batch/profiles.py" run "$SDIR/coastal_work" "$SDIR/coastal.json" > "$SDIR/coastal.log" 2>&1
  else
    blocked "no kit inverse_profiles (scripts/cp2_stage_kit.sh), no legacy kit/inverse launcher and no coastal fallback"
  fi
}

prune_P4() {   # built-in runner scratch left by a killed run (anchor dumps), then the hard-linked coastal copy (exact paths)
  local pr b
  while read -r pr b; do rm_dir_files "$OUT/P4/$pr.work"; done <<< "$(sc p4-runs)"
  local d="$OUT/P4/coastal_work"
  [[ "$SDIR" == "$OUT/P4" && -d "$d" ]] || return 0
  find "$d" -mindepth 1 -depth \( -type f -o -type l \) -delete
  find "$d" -mindepth 1 -depth -type d -empty -delete
  rmdir "$d" 2> /dev/null || echo "[cp2] $d not empty after pruning (kept)" >&2
}

# ------------------------------------------------------------------------------------------------ P5
stage_P5() {
  if [[ -x "$KIT/v4-prod" ]]; then   # legacy kit runner (lane m2-cp2-kit contract) wins when staged
    [[ -f "$KIT/v4-manifest.json" ]] || { blocked "kit v4-prod runner without v4-manifest.json"; return; }
    run_cmd v4_prod gpu "$(mf P5 v4_prod timeout_s)" "$KIT/v4-prod" "$KIT/v4-manifest.json" "$SDIR/v4.json" > "$SDIR/v4.log" 2>&1
    return
  fi
  # built-in: the merged V4-PROD gate, unmodified (scripts/gate_v4_prod.sh --mode gpu); its evidence is re-checked strictly by
  # cp2_score.py v4-gate.  Not wrapped in gpu(): the gate takes the machine GPU lock per command (a nested lock would deadlock).
  local g="$ROOT/scripts/gate_v4_prod.sh" exe="$BIN/val_prod/host/swangpu" f
  [[ -x "$g" ]] || { blocked "no kit v4-prod and no scripts/gate_v4_prod.sh"; return; }
  for f in "$exe" "$BIN/val/host/swangpu" "$BIN/batch_tool"; do
    [[ -x "$f" ]] || { blocked "no kit v4-prod; built-in gate_v4_prod.sh --mode gpu needs $f (run P0)"; return; }
  done
  sc v4-prewarm-ok "$V4ROOT/gate/${SHA:0:12}" --commit "$SHA" > "$SDIR/v4_prewarm.txt" 2>&1 || {
    blocked "no kit v4-prod; built-in V4-PROD gate: CPU chain not prewarmed for ${SHA:0:12} (off-slot, runbook §2.4: SWG_GATE_ROOT=$V4ROOT/gate SWG_V4_KEEP_RUNS=1 scripts/gate_v4_prod.sh --cpu-only)"
    return; }
  rm -f -- "$V4ROOT/gate_gpu.json" "$V4ROOT/gate_cpu_chain.json"   # never adapt a previous attempt's verdict
  run_cmd v4_gate env SWG_GATE_ROOT="$V4ROOT/gate" timeout "$(mf P5 v4_gate timeout_s)" nice -n 19 "$g" --mode gpu --bin "$BIN" \
    > "$SDIR/v4_gate.log" 2>&1
  for f in gate_gpu.json gate_cpu_chain.json; do [[ -f "$V4ROOT/$f" ]] && cp -- "$V4ROOT/$f" "$SDIR/$f"; done
  run_cmd v4_adapt timeout "$(mf P5 v4_adapt timeout_s)" "$PY" -I "$SCORE" v4-gate "$SDIR/gate_gpu.json" "$SDIR/gate_cpu_chain.json" \
    --commit "$SHA" --exe "$exe" --json "$SDIR/v4.json" > "$SDIR/v4_adapt.log" 2>&1
}

# ------------------------------------------------------------------------------------------------ main loop
for s in $STAGES; do
  SDIR="$OUT/$s"
  if [[ "$RESUME" == 1 ]] && receipt_ok "$s"; then note "$s: receipt for ${SHA:0:12} kept (--resume)"; continue; fi
  if [[ -d "$SDIR" ]]; then   # unfinished / non-passing earlier attempt: move aside by exact name, never reuse partial evidence
    mv -- "$SDIR" "$OUT/.stale-$s-$(date -u +%s%N)"
  fi
  rm -f -- "$OUT/receipts/$s.json"
  mkdir -p "$SDIR"
  note "$s: start (budget $(mf "$s" budget_s) s)"
  t0=$(date +%s.%N); u0=$(date -u +%FT%TZ)
  "stage_$s" || note "$s: stage function returned nonzero (its recorded commands decide the receipt)"
  t1=$(date +%s.%N)
  jw "$SDIR/times.json" "started_utc=str:$u0" "finished_utc=str:$(date -u +%FT%TZ)" \
    "wall_s=float:$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.3f", b-a}')"
  sc receipt "$s" "$OUT" --commit "$SHA" --arch "$ARCH" --kit "$KIT" || { echo "[cp2] receipt writer failed for $s" >&2; exit 1; }
  if declare -F "prune_$s" > /dev/null; then "prune_$s"; fi
  "$ROOT/scripts/agent/disk_check.sh" > "$SDIR/disk_check.txt" 2>&1 || note "$s: disk_check reported a problem (see $SDIR/disk_check.txt)"
done

# stale attempts hold only evidence superseded by a fresh receipt: drop their big files, keep logs
for d in "$OUT"/.stale-*; do [[ -d "$d" ]] || continue; find "$d" -type f \( -name '*.ncu-rep' -o -name '*.hot' -o -name '*.mat' -o -name '*.spc' -o -name '*.swgc' \) -delete; done

# ------------------------------------------------------------------------------------------------ score + seal
rc=0
sc score "$OUT" --commit "$SHA" --write > /dev/null || rc=$?
(cd "$OUT" && find . -type f ! -name SHA256SUMS -printf '%P\n' | sort | xargs -r -d '\n' sha256sum) > "$OUT/SHA256SUMS"
verdict="$(sc json-get "$OUT/summary.json" verdict)"
if [[ " $STAGES " == " $ALL_STAGES " && "$verdict" == PASS && "$rc" == 0 ]]; then   # seal ONLY a PASS over all six stages
  tar -C "$(dirname "$OUT")" -czf "$OUT.tar.gz" "$(basename "$OUT")"
  chmod -R a-w "$OUT"
  note "sealed $OUT (read-only) + $OUT.tar.gz ($(stat -c %s "$OUT.tar.gz") B)"
else
  note "verdict $verdict (stages: $STAGES): not sealed, stays writable; finish with --resume --out $OUT"
fi
note "verdict $verdict -> $OUT/summary.json"
exit "$rc"
