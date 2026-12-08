#!/usr/bin/env bash
# Pre-registered verification & paired idle-GPU timing gate for lane m6-fullphys-speed.
# Usage:
#   scripts/gate_m6_fullphys_speed.sh [--detached] [--out DIR] [--control-rev REV] [--runs N] [--fast] [--keep]
#
# Enforces AGENTS.md v1.8 + dev-record:
#   1. Clean -Werror CPU & CUDA builds + CTest (100% PASS)
#   2. Release audit (0 PTX, 0 spills/stack/lmem, 0 mutants in release, prod FP64 pos/neg controls)
#   3. Register & portability audit: sm_61 level <= 96 regs + offline sm_120 (strict & prod, 0 spills/stack/lmem) + 0 card literals
#   4. Unit/speed/racecheck/R1: m1pos_speed_test[_prod] CPU+CUDA, racecheck (0 hazards), m1pos_vram (<= 7.2 GB OTF), --profile-iter
#   5. V2 lockstep (free+resync, stored vs OTF QTL2, ADDDIS, SWLTA, B=8) + Hosted V3 strict (0 diffs) & prod F1 swgcmp
#   6. GPU idle preflight + Paired AB/BA idle-GPU timing (N >= 10, 95% bootstrap CI) vs --control-rev (default 7bbbfcd) for P1/P2 + P4 (12x warm pairs)
#   7. Strict JSON verification, atomic gate.json write, exact-path scratch cleanup + scripts/agent/disk_check.sh
set -euo pipefail
export LC_ALL=C

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ORIG_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
source "$ORIG_ROOT/scripts/host.sh"

DETACHED=0
KEEP=0
FAST=0
RUNS=10
CONTROL_REV="7bbbfcd"
OUT="${SWG_DATA}/m6-fullphys-speed"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --detached) DETACHED=1; shift ;;
    --keep) KEEP=1; shift ;;
    --fast) FAST=1; RUNS=3; shift ;;
    --out) OUT="$2"; shift 2 ;;
    --control-rev) CONTROL_REV="$2"; shift 2 ;;
    --runs) RUNS="$2"; shift 2 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"
# Remove any stale gate.json upfront so a failing run can NEVER leave a stale PASS artifact behind!
rm -f -- "$OUT/gate.json" "$OUT/gate.json.tmp"

NCPU="$(echo "$SWG_CPUS" | tr ',' '\n' | wc -l)"
TCPU="${SWG_CPUS_TIMING:-$(echo "$SWG_CPUS" | cut -d',' -f1)}"
export SWG_CPUS SWG_CPUS_TIMING="$TCPU"

pin_all() { taskset -c "$SWG_CPUS" nice -n 19 "$@"; }
pin_one() { taskset -c "$TCPU" nice -n 19 "$@"; }
gpu_exec() {
  local timeout_s=$1; shift
  setsid -w "$ROOT/scripts/gpu_run.sh" --label m6-fullphys-speed --timeout "$timeout_s" -- taskset -c "$TCPU" nice -n 19 "$@" </dev/null
}

ROOT="$ORIG_ROOT"
CAND_WT=""
CTRL_WT=""
cleanup() {
  local rc=$?
  if [[ "$KEEP" == 0 ]]; then
    if [[ -n "$CAND_WT" && -d "$CAND_WT" ]]; then
      git -C "$ORIG_ROOT" worktree remove --force "$CAND_WT" >/dev/null 2>&1 || true
      rm -rf -- "$CAND_WT"
    fi
    if [[ -n "$CTRL_WT" && -d "$CTRL_WT" ]]; then
      git -C "$ORIG_ROOT" worktree remove --force "$CTRL_WT" >/dev/null 2>&1 || true
      rm -rf -- "$CTRL_WT"
    fi
    rm -rf -- "$OUT/build" "$OUT/ctrl_build" "$OUT/tmp" "$OUT/caps" "$OUT/gate.json.tmp"
    git -C "$ORIG_ROOT" worktree prune >/dev/null 2>&1 || true
  fi
  return "$rc"
}
trap cleanup EXIT

HEAD_SHA="$(git -C "$ORIG_ROOT" rev-parse HEAD)"
CTRL_SHA="$(git -C "$ORIG_ROOT" rev-parse "$CONTROL_REV")"
DIRTY="true"
EXT_SRC="${SWG_EXTERNAL:-$ORIG_ROOT/external}"
if [[ ! -d "$EXT_SRC/swan4151" && -d "$HOME/src/swan_gpu/external/swan4151" ]]; then
  EXT_SRC="$HOME/src/swan_gpu/external"
fi

if [[ "$DETACHED" == 1 ]]; then
  CAND_WT="$OUT/wt_cand"
  if [[ -d "$CAND_WT" ]]; then
    git -C "$ORIG_ROOT" worktree remove --force "$CAND_WT" >/dev/null 2>&1 || true
    rm -rf -- "$CAND_WT"
  fi
  git -C "$ORIG_ROOT" worktree prune >/dev/null 2>&1 || true
  git -C "$ORIG_ROOT" worktree add --detach "$CAND_WT" "$HEAD_SHA" >/dev/null
  ln -s "$EXT_SRC" "$CAND_WT/external"
  ROOT="$CAND_WT"
  DIRTY="false"
else
  if git -C "$ORIG_ROOT" diff --quiet && git -C "$ORIG_ROOT" diff --cached --quiet; then
    DIRTY="false"
  fi
fi

rm -rf -- "$OUT/json" "$OUT/tmp" "$OUT/caps" "$OUT/build" "$OUT/ctrl_build"
mkdir -p "$OUT/json" "$OUT/tmp" "$OUT/caps" "$OUT/build"
BUILD_CPU="$OUT/build/cpu"
BUILD_CUDA="$OUT/build/cuda"
LOG_DIR="$OUT/json"

echo "[m6-gate] root=$ROOT sha=$HEAD_SHA dirty=$DIRTY control=$CTRL_SHA runs=$RUNS cpus=$SWG_CPUS ncpu=$NCPU tcpu=$TCPU"

# 1. Clean -Werror CPU & CUDA builds + CTest
echo "[m6-gate] Step 1: CPU & CUDA -Werror builds + CTest"
pin_all cmake -S "$ROOT" -B "$BUILD_CPU" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++ -DSWG_CUDA=OFF -DSWG_PRESET_NAME=cpu
pin_all cmake --build "$BUILD_CPU" -j"$NCPU"
pin_all setarch "$(uname -m)" -R ctest --test-dir "$BUILD_CPU" --output-on-failure -j"$NCPU" \
  | tee "$LOG_DIR/ctest_cpu.log"

pin_all cmake -S "$ROOT" -B "$BUILD_CUDA" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++ -DSWG_CUDA=ON \
  -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" -DCMAKE_CUDA_HOST_COMPILER="$CUDAHOSTCXX" \
  -DSWG_PRESET_NAME=cuda
pin_all cmake --build "$BUILD_CUDA" -j"$NCPU"
pin_all setarch "$(uname -m)" -R ctest --test-dir "$BUILD_CUDA" --output-on-failure -j"$NCPU" \
  | tee "$LOG_DIR/ctest_cuda.log"

# 2. Release audit + sm_61 & offline sm_120 register/spill proof + zero card literals audit
echo "[m6-gate] Step 2: audit_release.py + sm_61 & offline sm_120 register/spill check + card-literal audit"
python3 "$ROOT/tests/m1pos/audit_release.py" --build-cuda "$BUILD_CUDA" --json "$LOG_DIR/audit_release.json"

python3 - "$BUILD_CUDA" "$ROOT" "$LOG_DIR/sm61_regs.json" <<'PY'
import json, re, subprocess, sys
bdir, root, outp = sys.argv[1], sys.argv[2], sys.argv[3]
# Card-literal check on non-comment executable lines of edited M1-POS CUDA/device files
bad_lits = []
pat = re.compile(r"\b(49152|32768|16384|sm_61|1080)\b|48\s*\*\s*1024")
for rel in ("src/phys/m1pos_fast.h", "src/phys/m1pos_point.h", "src/point/m1pos_exec_cuda.cu"):
    with open(f"{root}/{rel}", encoding="utf-8") as f:
        for ln_no, ln in enumerate(f, 1):
            code = ln.split("//", 1)[0]
            if pat.search(code):
                bad_lits.append(f"{rel}:{ln_no}:{code.strip()}")
assert not bad_lits, f"hardcoded card literals found: {bad_lits}"

res = {"card_literals": bad_lits}
for label, so in (("strict", f"{bdir}/libswg_host.so"), ("prod", f"{bdir}/libswg_host_prod.so")):
    out = subprocess.check_output(["cuobjdump", "--dump-resource-usage", so], text=True)
    rows = []
    for m in re.finditer(r"Function\s+([^:]+):\s*\n\s*REG:(\d+)\s+STACK:(\d+)\s+SHARED:(\d+)\s+LOCAL:(\d+)", out):
        fn, reg, stk, shm, loc = m.groups()
        if "M1PosPointFn" in fn and "M1PosModeE0" in fn:
            dem = subprocess.check_output(["c++filt", fn.strip()], text=True).strip()
            k = re.search(r"(level|queue|coop)_kernel", dem).group(1)
            lane = "Warp" if "WarpLane" in dem else "Block"
            var = {"0": "Flat", "1": "SmemDia", "2": "SmemNoDia"}[re.search(r"\(swg::phys::M1FastVariant\)(\d+)", dem).group(1)]
            r = {"variant": var, "kernel": k, "lane": lane, "reg": int(reg), "stack": int(stk), "local": int(loc)}
            rows.append(r)
            assert r["stack"] == 0 and r["local"] == 0, f"spill/stack/local on sm_61 {label}: {r}"
            if var in ("SmemDia", "SmemNoDia") and k == "level":
                assert r["reg"] <= 96, f"sm_61 level reg > 96: {label} {r}"
    assert len(rows) == 18, f"expected 18 fast kernels in {label}, got {len(rows)}"
    res[label] = rows
json.dump(res, open(outp, "w"), indent=2)
print("[m6-gate] sm_61 level regs <= 96, 0 spills/stack/lmem, 0 card literals verified")
PY

INC="-I$ROOT/src -I$ROOT/external"
(pin_all nvcc -std=c++17 -O3 -arch=sm_120 --expt-relaxed-constexpr -lineinfo \
  -DSWG_CUDA_STRICT=1 -DNDEBUG $INC -Xptxas=-v,-warn-spills,-warn-lmem-usage,-Werror \
  -c "$ROOT/src/point/m1pos_exec_cuda.cu" -o "$OUT/tmp/sm120_strict.o" \
  > "$LOG_DIR/sm120_strict_ptxas.log" 2>&1) &
P_S120=$!
(pin_all nvcc -std=c++17 -O3 -arch=sm_120 --expt-relaxed-constexpr -lineinfo \
  -DSWG_FP_PROFILE_PROD=1 -DNDEBUG $INC -Xptxas=-v,-warn-spills,-warn-lmem-usage,-Werror \
  -c "$ROOT/src/point/m1pos_exec_cuda.cu" -o "$OUT/tmp/sm120_prod.o" \
  > "$LOG_DIR/sm120_prod_ptxas.log" 2>&1) &
P_P120=$!
wait "$P_S120"
wait "$P_P120"
rm -f -- "$OUT/tmp/sm120_strict.o" "$OUT/tmp/sm120_prod.o"

python3 - "$LOG_DIR" <<'PY'
import json, re, subprocess, sys
logd = sys.argv[1]
out = {}
for prof in ("strict", "prod"):
    txt = open(f"{logd}/sm120_{prof}_ptxas.log", encoding="utf-8").read()
    rows = []
    for m in re.finditer(r"Compiling entry function '([^']+)' for 'sm_120'\n(.*?)\nptxas info\s*:\s*Used (\d+) registers", txt, re.S):
        fn, blk, reg = m.groups()
        if "M1PosPointFn" in fn and "M1PosModeE0" in fn:
            dem = subprocess.check_output(["c++filt", fn], text=True).strip()
            k = re.search(r"(level|queue|coop)_kernel", dem).group(1)
            lane = "Warp" if "WarpLane" in dem else "Block"
            var = {"0": "Flat", "1": "SmemDia", "2": "SmemNoDia"}[re.search(r"\(swg::phys::M1FastVariant\)(\d+)", dem).group(1)]
            sm = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", blk)
            assert sm is not None, f"missing ptxas stack/spill line for {fn}"
            stk, sst, sld = int(sm.group(1)), int(sm.group(2)), int(sm.group(3))
            assert stk == 0 and sst == 0 and sld == 0, f"sm_120 spill in {prof} {fn}: {stk}/{sst}/{sld}"
            rows.append({"variant": var, "kernel": k, "lane": lane, "reg": int(reg), "stack": stk, "spill_stores": sst, "spill_loads": sld})
    assert len(rows) == 18, f"expected 18 sm_120 fast kernels in {prof}, got {len(rows)}"
    out[prof] = rows
json.dump(out, open(f"{logd}/sm120_regs.json", "w"), indent=2)
print("[m6-gate] offline sm_120 strict+prod 18+18 fast kernels verified: 0 spills / 0 B stack / 0 B lmem")
PY

# 3. Oracle serial + inst attestation & capsule capture
echo "[m6-gate] Step 3: Oracle serial & inst attestation + capsule capture"
if [[ ! -x "$ROOT/oracle/build/serial/swan.exe" ]]; then
  if [[ -x "$ORIG_ROOT/oracle/build/serial/swan.exe" ]]; then
    mkdir -p "$ROOT/oracle/build"
    ln -sfn "$ORIG_ROOT/oracle/build/serial" "$ROOT/oracle/build/serial"
  elif [[ -x "$HOME/src/swan_gpu/oracle/build/serial/swan.exe" ]]; then
    mkdir -p "$ROOT/oracle/build"
    ln -sfn "$HOME/src/swan_gpu/oracle/build/serial" "$ROOT/oracle/build/serial"
  else
    pin_all "$ROOT/scripts/build_oracle.sh" serial
  fi
fi
if [[ ! -x "$ROOT/oracle/build/inst/swan.exe" ]]; then
  pin_all "$ROOT/scripts/build_oracle.sh" inst
fi
ORACLE_SHA="$(sha256sum "$ROOT/oracle/build/serial/swan.exe" | awk '{print $1}')"
echo "[m6-gate] serial oracle sha256=$ORACLE_SHA"

# Capture capsules cleanly in parallel on CPUs (SWG_CAPSULE=<prefix> SWG_CAPSULE_MAX=1)
CAP_PIDS=()
for c in haringvliet01 canairy_parent canairy_nest m1b_wind_cap m1b_nl_triad_lta; do
  (
    rdir="$OUT/tmp/caprun_${c}"
    rm -rf -- "$rdir"
    SWG_ADMIT=implemented SWG_BACKEND=cpu SWG_CAPSULE="$OUT/caps/${c}" SWG_CAPSULE_MAX=1 \
      pin_all "$ROOT/tests/m1a/run_host.sh" "$BUILD_CUDA/val/host/swangpu" "$c" "$rdir" >/dev/null
    rm -rf -- "$rdir"
    [[ -f "$OUT/caps/${c}.0001.swgc" ]]
  ) &
  CAP_PIDS+=($!)
done
for pid in "${CAP_PIDS[@]}"; do
  wait "$pid"
done
echo "[m6-gate] 5/5 capsules captured"

# 4. m1pos_speed_test + racecheck + m1pos_vram (R1) + --profile-iter
echo "[m6-gate] Step 4: m1pos_speed_test, racecheck, m1pos_vram (R1), --profile-iter"
cat > "$OUT/tmp/step4_gpu.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
"$BUILD_CUDA/m1pos_speed_test" --backend cuda > "$LOG_DIR/speed_test_strict.json"
"$BUILD_CUDA/m1pos_speed_test_prod" --backend cuda > "$LOG_DIR/speed_test_prod.json"
"$BUILD_CUDA/m1pos_speed_a1" > "$LOG_DIR/speed_a1.json"
compute-sanitizer --tool racecheck --error-exitcode 1 "$BUILD_CUDA/m1pos_speed_test" --backend cuda > "$LOG_DIR/racecheck_strict.log" 2>&1
compute-sanitizer --tool racecheck --error-exitcode 1 "$BUILD_CUDA/m1pos_speed_test_prod" --backend cuda > "$LOG_DIR/racecheck_prod.log" 2>&1
"$BUILD_CUDA/m1pos_vram" > "$LOG_DIR/m1pos_vram.json"
"$BUILD_CUDA/m1pos_bench" "$OUT/caps/canairy_parent.0001.swgc" --backend cuda --executor levels --mapping warp --batch 1 --qtl2 stored --runs 1 --warmup 0 --profile-iter 2 --json "$LOG_DIR/profile_iter_smoke.json"
for bad_pi in abc -3 0 999; do
  set +e
  "$BUILD_CUDA/m1pos_bench" "$OUT/caps/canairy_parent.0001.swgc" --backend cuda --executor levels --mapping warp --batch 1 --runs 1 --warmup 0 --profile-iter "\$bad_pi" >/dev/null 2>&1
  brc=\$?
  set -e
  if [[ "\$brc" -ne 2 ]]; then
    echo "FAIL expected rc=2 for --profile-iter \$bad_pi, got \$brc" >&2
    exit 1
  fi
done
EOF
chmod +x "$OUT/tmp/step4_gpu.sh"
gpu_exec 360 "$OUT/tmp/step4_gpu.sh"

# 5. V2 Lockstep & Hosted V3 (strict 0 diffs + prod F1 swgcmp) case by case (generate -> check -> delete!)
echo "[m6-gate] Step 5: V2 lockstep + Hosted V3 strict & prod F1 swgcmp"
SP_VARS=(SWG_SP_FILE=sp.swgsp SWG_SP_SWEEPSTATE=all SWG_SP_ITERSTATE=all SWG_SP_VISIT=all SWG_SP_PT_ITERS=none)
TOL_OUT="$ROOT/tests/tolerances/outputs.proposed.json"
TOL_HOT="$ROOT/tests/tolerances/state.freerun.proposed.json"
SERIAL_WALL_FILE="$LOG_DIR/serial_wall.json"
echo "{}" > "$SERIAL_WALL_FILE"

make_hosted_run_json() {
  python3 - "$1" "$2" "$3" "$4" <<'PY'
import hashlib, json, os, sys
ser_dir, run_dir, variant, exe_path = sys.argv[1:5]
sr = json.load(open(os.path.join(ser_dir, "run.json")))
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
outs = sorted(f for f in sr["outputs"] if os.path.isfile(os.path.join(run_dir, f)))
rj = {
    "case": sr["case"], "variant": variant, "exe_sha256": sha(exe_path),
    "deck_sha256": sha(os.path.join(run_dir, "INPUT")) if os.path.isfile(os.path.join(run_dir, "INPUT")) else sr.get("deck_sha256"),
    "status": "ok", "iterations": sr["iterations"], "outputs": outs,
}
json.dump(rj, open(os.path.join(run_dir, "run.json"), "w"), indent=2)
PY
}

run_v2v3_case() {
  local case_name=$1
  local ser="$OUT/tmp/${case_name}_ser"
  local inst="$OUT/tmp/${case_name}_inst"
  local v3s="$OUT/tmp/${case_name}_v3s"
  local v3p="$OUT/tmp/${case_name}_v3p"
  rm -rf -- "$ser" "$inst" "$v3s" "$v3p"
  pin_one "$ROOT/scripts/run_case.sh" "$case_name" serial "$ser"
  pin_one env "${SP_VARS[@]}" "$ROOT/scripts/run_case.sh" "$case_name" inst "$inst"
  local sp="$inst/sp.swgsp"
  local cap="$OUT/caps/${case_name}.0001.swgc"

  # Record measured serial wall time from run.json
  python3 - "$SERIAL_WALL_FILE" "$case_name" "$ser/run.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
r = json.load(open(sys.argv[3]))
d[sys.argv[2]] = float(r["wall_s"])
json.dump(d, open(sys.argv[1], "w"), indent=2)
PY

  pin_all "$BUILD_CUDA/m1pos_lockstep" "$cap" "$sp" --backend cpu --executor levels --qtl2 stored --json "$LOG_DIR/${case_name}_v2_cpu.json"

  if [[ "$case_name" == "canairy_nest" ]]; then
    python3 "$ROOT/oracle/tools/caseman.py" stage canairy_nest "$v3s"
    cp "$OUT/tmp/gpu_nestbnd_strict" "$v3s/nestbnd_20260320_06"
    python3 "$ROOT/oracle/tools/caseman.py" stage canairy_nest "$v3p"
    cp "$OUT/tmp/gpu_nestbnd_prod"   "$v3p/nestbnd_20260320_06"
  fi

  cat > "$OUT/tmp/v2v3_${case_name}.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
"$BUILD_CUDA/m1pos_lockstep" "$cap" "$sp" --backend cuda --executor levels --mapping cta  --qtl2 stored --json "$LOG_DIR/${case_name}_v2_levels_stored.json"
"$BUILD_CUDA/m1pos_lockstep" "$cap" "$sp" --backend cuda --executor levels --mapping cta  --qtl2 otf    --json "$LOG_DIR/${case_name}_v2_levels_otf.json"
"$BUILD_CUDA/m1pos_lockstep" "$cap" "$sp" --backend cuda --executor graph  --mapping cta  --qtl2 stored --json "$LOG_DIR/${case_name}_v2_graph.json"
"$BUILD_CUDA/m1pos_lockstep" "$cap" "$sp" --backend cuda --executor coop   --mapping cta  --qtl2 stored --json "$LOG_DIR/${case_name}_v2_coop.json"
"$BUILD_CUDA/m1pos_lockstep" "$cap" "$sp" --backend cuda --executor queue  --mapping cta  --qtl2 stored --json "$LOG_DIR/${case_name}_v2_queue_cta.json"
"$BUILD_CUDA/m1pos_lockstep" "$cap" "$sp" --backend cuda --executor queue  --mapping warp --qtl2 stored --json "$LOG_DIR/${case_name}_v2_queue_warp.json"
"$BUILD_CUDA/m1pos_lockstep" "$cap" "$sp" --backend cuda --executor queue  --mapping cta  --resync      --json "$LOG_DIR/${case_name}_v2_resync.json"
"$BUILD_CUDA/m1pos_lockstep" "$cap"       --backend cuda --executor queue  --mapping cta  --batch 8 --singles --json "$LOG_DIR/${case_name}_v2_b8.json"
set +e
"$BUILD_CUDA/m1pos_lockstep_prod" "$cap" "$sp" --backend cuda --executor queue --mapping cta --json "$LOG_DIR/${case_name}_v2_prod.json"
prc=\$?
set -e
if [[ "\$prc" -ne 0 && "\$prc" -ne 1 ]]; then echo "m1pos_lockstep_prod unexpected rc=\$prc" >&2; exit "\$prc"; fi
if [[ "$case_name" == "canairy_nest" ]]; then
  (cd "$v3s" && SWG_ADMIT=implemented SWG_FALLBACK=none SWG_BACKEND=cuda "$BUILD_CUDA/val/host/swangpu" > console.log 2> stderr.txt)
  (cd "$v3p" && SWG_ADMIT=implemented SWG_FALLBACK=none SWG_BACKEND=cuda "$BUILD_CUDA/val_prod/host/swangpu" > console.log 2> stderr.txt)
else
  SWG_ADMIT=implemented SWG_FALLBACK=none SWG_BACKEND=cuda "$ROOT/tests/m1a/run_host.sh" "$BUILD_CUDA/val/host/swangpu" "$case_name" "$v3s"
  SWG_ADMIT=implemented SWG_FALLBACK=none SWG_BACKEND=cuda "$ROOT/tests/m1a/run_host.sh" "$BUILD_CUDA/val_prod/host/swangpu" "$case_name" "$v3p"
fi
EOF
  chmod +x "$OUT/tmp/v2v3_${case_name}.sh"
  gpu_exec 360 "$OUT/tmp/v2v3_${case_name}.sh"

  python3 "$ROOT/tests/m1a/cmp_run.py" "$ser" "$v3s" --backend cuda --json "$LOG_DIR/${case_name}_v3_strict_cmp.json"
  make_hosted_run_json "$ser" "$v3s" "cuda_strict" "$BUILD_CUDA/val/host/swangpu"
  make_hosted_run_json "$ser" "$v3p" "cuda_prod" "$BUILD_CUDA/val_prod/host/swangpu"
  PYTHONPATH="$ROOT/tools" python3 -m swgcmp compare --mode strict --case "$case_name" \
    --out "$LOG_DIR/${case_name}_v3_strict_swgcmp.json" "$ser" "$v3s"
  PYTHONPATH="$ROOT/tools" python3 -m swgcmp compare --mode prod --tol "$TOL_HOT" --case "$case_name" \
    --out "$LOG_DIR/${case_name}_v3_prod_hot_swgcmp.json" "$ser/swg_final.hot" "$v3p/swg_final.hot"
  if [[ "$case_name" == "haringvliet01" ]]; then
    PYTHONPATH="$ROOT/tools" python3 -m swgcmp compare --mode prod --tol "$TOL_OUT" \
      --only '^(?!.*\.spc\.).*' --case haringvliet01 \
      --out "$LOG_DIR/haringvliet01_v3_prod_rundir_swgcmp.json" "$ser" "$v3p"
  fi

  if [[ "$case_name" == "canairy_parent" ]]; then
    cp "$v3s/nestbnd_20260320_06" "$OUT/tmp/gpu_nestbnd_strict"
    cp "$v3p/nestbnd_20260320_06" "$OUT/tmp/gpu_nestbnd_prod"
  fi
  rm -rf -- "$ser" "$inst" "$v3s" "$v3p"
}

run_v2v3_case haringvliet01
run_v2v3_case canairy_parent
run_v2v3_case canairy_nest
rm -f -- "$OUT/tmp/gpu_nestbnd_strict" "$OUT/tmp/gpu_nestbnd_prod"

# ADDDIS (m1b_wind_cap) & SWLTA (m1b_nl_triad_lta)
for c in m1b_wind_cap m1b_nl_triad_lta; do
  inst="$OUT/tmp/${c}_inst"
  rm -rf -- "$inst"
  pin_one env "${SP_VARS[@]}" "$ROOT/scripts/run_case.sh" "$c" inst "$inst"
  sp="$inst/sp.swgsp"
  cap="$OUT/caps/${c}.0001.swgc"
  if [[ "$c" == "m1b_wind_cap" ]]; then
    cat > "$OUT/tmp/adddis.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
"$BUILD_CUDA/m1pos_lockstep" "$cap" "$sp" --backend cuda --executor queue --mapping cta --json "$LOG_DIR/wc_adddis_strict_prep.json"
"$BUILD_CUDA/m1pos_lockstep" "$cap" "$sp" --backend cuda --executor queue --mapping cta --force-serial-adddis --json "$LOG_DIR/wc_adddis_strict_ser.json"
set +e
"$BUILD_CUDA/m1pos_lockstep_prod" "$cap" "$sp" --backend cuda --executor queue --mapping cta --json "$LOG_DIR/wc_adddis_prod_prep.json"
rc1=\$?
"$BUILD_CUDA/m1pos_lockstep_prod" "$cap" "$sp" --backend cuda --executor queue --mapping cta --force-serial-adddis --json "$LOG_DIR/wc_adddis_prod_ser.json"
rc2=\$?
set -e
[[ "\$rc1" -eq 0 || "\$rc1" -eq 1 ]]
[[ "\$rc2" -eq 0 || "\$rc2" -eq 1 ]]
EOF
    chmod +x "$OUT/tmp/adddis.sh"
    gpu_exec 180 "$OUT/tmp/adddis.sh"
  else
    gpu_exec 180 "$BUILD_CUDA/m1pos_lockstep" "$cap" "$sp" --backend cuda --executor queue --mapping cta --json "$LOG_DIR/lta_v2_strict.json"
  fi
  rm -rf -- "$inst"
done

# 6. GPU idle preflight + Paired AB/BA idle-GPU timing vs --control-rev (P1, P2, AND P4 12x warm pairs!)
echo "[m6-gate] Step 6: Build control $CTRL_SHA + GPU idle preflight + Paired AB/BA (N=$RUNS) & P4 12x warm pairs"
CTRL_WT="$OUT/wt_ctrl"
if [[ -d "$CTRL_WT" ]]; then
  git -C "$ORIG_ROOT" worktree remove --force "$CTRL_WT" >/dev/null 2>&1 || true
  rm -rf -- "$CTRL_WT"
fi
git -C "$ORIG_ROOT" worktree add --detach "$CTRL_WT" "$CTRL_SHA" >/dev/null
ln -s "$EXT_SRC" "$CTRL_WT/external"
CTRL_BUILD="$OUT/ctrl_build"
pin_all cmake -S "$CTRL_WT" -B "$CTRL_BUILD" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++ -DSWG_CUDA=ON \
  -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" -DCMAKE_CUDA_HOST_COMPILER="$CUDAHOSTCXX" \
  -DSWG_PRESET_NAME=cuda
pin_all cmake --build "$CTRL_BUILD" -j"$NCPU" --target m1pos_bench m1pos_bench_prod swg-serve swg-serve_val

# Capture GPU idle preflight right before paired timing
python3 - "$LOG_DIR/gpu_idle_preflight.json" <<'PY'
import json, subprocess, sys, time
q_gpu = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,clocks.gr,clocks.mem",
     "--format=csv,noheader"], text=True).strip()
q_apps = subprocess.check_output(
    ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"], text=True).strip()
apps = [ln.strip() for ln in q_apps.splitlines() if ln.strip()]
doc = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "gpu": q_gpu, "compute_apps": apps, "compute_apps_count": len(apps)}
json.dump(doc, open(sys.argv[1], "w"), indent=2)
print("[m6-gate] GPU idle preflight:", doc)
PY

# Helper script for P4 12x Canairy warm pairs (identical protocol to gate_m1pos.py!)
cat > "$OUT/tmp/run_p4_serve.py" <<'PY'
import json, math, os, subprocess, sys, time
srv_rel, srv_val, cap_p, cap_n, out_json = sys.argv[1:6]
allow_root = os.path.dirname(os.path.abspath(cap_p))

def _sf(s):
    v = float(s)
    if not math.isfinite(v):
        raise ValueError(s)
    return v
def _sc(s):
    raise ValueError(s)
def _nd(pairs):
    d = {}
    for k, v in pairs:
        if k in d:
            raise ValueError(k)
        d[k] = v
    return d
def loads_strict(s):
    return json.loads(s, parse_float=_sf, parse_constant=_sc, object_pairs_hook=_nd)

def run_rel_refusal():
    env = dict(os.environ, SWG_ADMIT="implemented")
    p = subprocess.Popen([srv_rel, "--backend", "cuda", "--allow-root", allow_root],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    rel_resp = []
    try:
        for nm, cp in (("p", cap_p), ("n", cap_n)):
            p.stdin.write(json.dumps({"op": "load_m1pos", "name": nm, "capsule": cp, "as_parent": nm == "p"}) + "\n")
            p.stdin.flush()
            rel_resp.append(loads_strict(p.stdout.readline()))
        p.stdin.write(json.dumps({"op": "shutdown"}) + "\n")
        p.stdin.flush()
        p.wait(timeout=60)
        refused = (len(rel_resp) == 2 and all(r.get("ok") is False and "feature gate refused" in str(r.get("error")) for r in rel_resp))
        return refused, [r.get("error") for r in rel_resp]
    finally:
        if p.poll() is None:
            p.kill()

rel_refused, rel_errs = run_rel_refusal()

env = dict(os.environ, SWG_ADMIT="implemented")
srv = subprocess.Popen([srv_val, "--backend", "cuda", "--allow-root", allow_root],
                       stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
def call(req):
    srv.stdin.write(json.dumps(req) + "\n")
    srv.stdin.flush()
    line = srv.stdout.readline()
    r = loads_strict(line)
    if not r.get("ok"):
        raise RuntimeError(f"swg-serve_val error: {r}")
    return r

hello = call({"op": "hello"})
lp = call({"op": "load_m1pos", "name": "parent", "capsule": cap_p, "as_parent": True, "executor": "queue", "mapping": "cta"})
ln = call({"op": "load_m1pos", "name": "nest", "capsule": cap_n, "as_parent": False, "executor": "queue", "mapping": "cta"})
call({"op": "plan", "name": "p2n", "parent": "parent",
      "ngrid": {"xpn": -16.82, "ypn": 27.99, "alpn": 0.0, "xlenn": 0.16, "ylenn": 0.11, "mxn": 314, "myn": 245}})
# 1 warmup pair
sp0 = call({"op": "solve_m1pos", "name": "parent", "extract_plan": "p2n"})
sn0 = call({"op": "solve_m1pos", "name": "nest", "apply_token": sp0["token"], "closed": True})
st0 = call({"op": "stats"})

pairs = []
t0 = time.perf_counter()
for _ in range(12):
    tp0 = time.perf_counter()
    sp = call({"op": "solve_m1pos", "name": "parent", "extract_plan": "p2n"})
    sn = call({"op": "solve_m1pos", "name": "nest", "apply_token": sp["token"], "closed": True})
    pairs.append({
        "pair_s": round(time.perf_counter() - tp0, 6),
        "parent_solve_ms": round(sp["solve_us"] / 1e3, 3),
        "extract_ms": round(sp["extract_us"] / 1e3, 3),
        "nest_in_ms": round(sn["nest_in_us"] / 1e3, 3),
        "nest_solve_ms": round(sn["solve_us"] / 1e3, 3),
        "parent_ac2_crc32": sp["ac2_crc32"],
        "nest_ac2_crc32": sn["ac2_crc32"],
        "bnd_written": sn["bnd_written"],
    })
wall_12 = time.perf_counter() - t0
st1 = call({"op": "stats"})
call({"op": "shutdown"})
srv.wait(timeout=30)

p_crcs = sorted(set(p["parent_ac2_crc32"] for p in pairs))
n_crcs = sorted(set(p["nest_ac2_crc32"] for p in pairs))
res = {
    "ok": (st0["device_allocs"] == st1["device_allocs"] and len(p_crcs) == 1 and len(n_crcs) == 1
           and all(p["bnd_written"] == 724 for p in pairs) and rel_refused
           and lp.get("admission") == "gpu-implemented" and ln.get("admission") == "gpu-implemented"),
    "release_cuda_refused": rel_refused,
    "release_errors": rel_errs,
    "device": hello.get("device"),
    "pairs_count": len(pairs),
    "total_wall_s": round(wall_12, 6),
    "per_pair_mean_s": round(wall_12 / 12.0, 6),
    "per_pair_median_s": round(sorted(p["pair_s"] for p in pairs)[6], 6),
    "allocs_before": st0["device_allocs"],
    "allocs_after": st1["device_allocs"],
    "parent_ac2_crc32": p_crcs[0],
    "nest_ac2_crc32": n_crcs[0],
    "parent_solve_ms_med": sorted(p["parent_solve_ms"] for p in pairs)[6],
    "extract_ms_med": sorted(p["extract_ms"] for p in pairs)[6],
    "nest_in_ms_med": sorted(p["nest_in_ms"] for p in pairs)[6],
    "nest_solve_ms_med": sorted(p["nest_solve_ms"] for p in pairs)[6],
    "pairs": pairs,
}
json.dump(res, open(out_json, "w"), indent=2, sort_keys=True)
print(json.dumps({k: res[k] for k in ("ok", "release_cuda_refused", "total_wall_s", "per_pair_mean_s", "allocs_before", "allocs_after", "parent_ac2_crc32", "nest_ac2_crc32")}))
sys.exit(0 if res["ok"] else 1)
PY

python3 - "$CTRL_BUILD" "$BUILD_CUDA" "$OUT/caps" "$LOG_DIR" "$RUNS" "$ROOT/scripts/gpu_run.sh" "$TCPU" "$OUT/tmp/run_p4_serve.py" "$SERIAL_WALL_FILE" <<'PY'
import json, os, random, statistics, subprocess, sys
ctrl_b, cand_b, caps, logd, runs, gpurun, tcpu, p4_py, swf = (
    sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), sys.argv[6], sys.argv[7], sys.argv[8], sys.argv[9]
)
ser_wall = json.load(open(swf))

# (tag, case, batch, ctrl_exec, ctrl_map, cand_exec, cand_map, prof)
SPECS = [
    ("p1_har_strict", "haringvliet01",  1, "queue", "cta", "graph",  "hybrid", "strict"),
    ("p1_har_prod",   "haringvliet01",  1, "queue", "cta", "levels", "cta",    "prod"),
    ("p1_cp_strict",  "canairy_parent", 1, "queue", "cta", "queue",  "cta",    "strict"),
    ("p1_cp_prod",    "canairy_parent", 1, "queue", "cta", "queue",  "cta",    "prod"),
    ("p1_cn_strict",  "canairy_nest",   1, "queue", "cta", "queue",  "cta",    "strict"),
    ("p1_cn_prod",    "canairy_nest",   1, "queue", "cta", "queue",  "cta",    "prod"),
    ("p2_har_strict", "haringvliet01",  8, "queue", "cta", "graph",  "hybrid", "strict"),
    ("p2_har_prod",   "haringvliet01",  8, "queue", "cta", "graph",  "hybrid", "prod"),
    ("p2_cp_strict",  "canairy_parent", 8, "queue", "cta", "levels", "warp",   "strict"),
    ("p2_cp_prod",    "canairy_parent", 8, "queue", "cta", "levels", "warp",   "prod"),
]

script_lines = ["#!/usr/bin/env bash", "set -euo pipefail"]
for tag, case, batch, ce, cm, ne, nm, prof in SPECS:
    bin_name = "m1pos_bench" if prof == "strict" else "m1pos_bench_prod"
    extra = "--distinct-forcing" if batch > 1 else ""
    cap = f"{caps}/{case}.0001.swgc"
    for i in range(runs):
        a_cmd = f"{ctrl_b}/{bin_name} {cap} --backend cuda --executor {ce} --mapping {cm} --batch {batch} {extra} --warmup 1 --runs 1 --json {logd}/pair_{tag}_ctrl_{i}.json >/dev/null"
        b_cmd = f"{cand_b}/{bin_name} {cap} --backend cuda --executor {ne} --mapping {nm} --batch {batch} {extra} --warmup 1 --runs 1 --json {logd}/pair_{tag}_cand_{i}.json >/dev/null"
        if i % 2 == 0:
            script_lines += [a_cmd, b_cmd]
        else:
            script_lines += [b_cmd, a_cmd]

# Also run paired P4 12x Canairy warm pairs (control vs candidate) inside the same quiet GPU lock!
script_lines.append(
    f"python3 {p4_py} {ctrl_b}/swg-serve {ctrl_b}/swg-serve_val {caps}/canairy_parent.0001.swgc {caps}/canairy_nest.0001.swgc {logd}/p4_serve_12x_ctrl.json"
)
script_lines.append(
    f"python3 {p4_py} {cand_b}/swg-serve {cand_b}/swg-serve_val {caps}/canairy_parent.0001.swgc {caps}/canairy_nest.0001.swgc {logd}/p4_serve_12x_cand.json"
)

sh_path = f"{logd}/paired_abba.sh"
open(sh_path, "w").write("\n".join(script_lines) + "\n")
os.chmod(sh_path, 0o755)
subprocess.check_call(["setsid", "-w", gpurun, "--label", "m6-fullphys-speed", "--timeout", "2700", "--",
                       "taskset", "-c", tcpu, "nice", "-n", "19", sh_path], stdin=subprocess.DEVNULL)

rng = random.Random(20261207)
summary = {}
for tag, case, batch, ce, cm, ne, nm, prof in SPECS:
    ct, nt, ratios = [], [], []
    crc_match = True
    cand_crcs = None
    for i in range(runs):
        cd = json.load(open(f"{logd}/pair_{tag}_ctrl_{i}.json"))
        nd = json.load(open(f"{logd}/pair_{tag}_cand_{i}.json"))
        ct.append(cd["median_s"])
        nt.append(nd["median_s"])
        ratios.append(cd["median_s"] / nd["median_s"])
        if cand_crcs is None:
            cand_crcs = nd["case_ac2_crc32"]
        else:
            assert nd["case_ac2_crc32"] == cand_crcs, f"non-deterministic CRCs in {tag} run {i}"
        if prof == "strict" and cd["case_ac2_crc32"] != nd["case_ac2_crc32"]:
            crc_match = False
        if batch > 1:
            assert type(nd["unique_case_crcs"]) is int and nd["unique_case_crcs"] == batch
        os.remove(f"{logd}/pair_{tag}_ctrl_{i}.json")
        os.remove(f"{logd}/pair_{tag}_cand_{i}.json")
    assert crc_match, f"strict CRC mismatch on {tag}!"
    boots = sorted(statistics.median(rng.choices(ratios, k=len(ratios))) for _ in range(2000))
    cand_med = statistics.median(nt)
    sw_total = ser_wall.get(case, 0.0) * float(batch)
    vs_serial = round(sw_total / cand_med, 2) if sw_total > 0 and cand_med > 0 else None
    summary[tag] = {
        "case": case, "batch": batch, "profile": prof, "runs": runs,
        "ctrl_exec": f"{ce}/{cm}", "cand_exec": f"{ne}/{nm}",
        "ctrl_median_s": round(statistics.median(ct), 4),
        "cand_median_s": round(cand_med, 4),
        "cand_min_s": round(min(nt), 4),
        "cand_max_s": round(max(nt), 4),
        "speedup_vs_ctrl": round(statistics.median(ratios), 3),
        "speedup_vs_ctrl_ci95": [round(boots[50], 3), round(boots[1949], 3)],
        "serial_wall_s": round(sw_total, 3),
        "speedup_vs_serial": vs_serial,
        "strict_crc_match": crc_match,
        "cand_case_ac2_crc32": cand_crcs,
    }
    print(f"  [AB/BA {tag:14s}] ctrl={summary[tag]['ctrl_median_s']:.4f}s -> cand={summary[tag]['cand_median_s']:.4f}s "
          f"({summary[tag]['speedup_vs_ctrl']:.2f}x, 95%CI {summary[tag]['speedup_vs_ctrl_ci95']}, vsSerial={vs_serial}x) crc={crc_match}")

p4_ctrl = json.load(open(f"{logd}/p4_serve_12x_ctrl.json"))
p4_cand = json.load(open(f"{logd}/p4_serve_12x_cand.json"))
assert p4_ctrl["ok"] is True and p4_cand["ok"] is True
assert p4_ctrl["parent_ac2_crc32"] == p4_cand["parent_ac2_crc32"]
assert p4_ctrl["nest_ac2_crc32"] == p4_cand["nest_ac2_crc32"]
pair_ser_12 = 12.0 * (ser_wall.get("canairy_parent", 0.0) + ser_wall.get("canairy_nest", 0.0))
p4_sum = {
    "ctrl_total_wall_s": p4_ctrl["total_wall_s"],
    "cand_total_wall_s": p4_cand["total_wall_s"],
    "cand_per_pair_median_s": p4_cand["per_pair_median_s"],
    "speedup_vs_ctrl": round(p4_ctrl["total_wall_s"] / p4_cand["total_wall_s"], 3),
    "serial_12x_wall_s": round(pair_ser_12, 3),
    "speedup_vs_serial": round(pair_ser_12 / p4_cand["total_wall_s"], 2) if pair_ser_12 > 0 else None,
    "parent_ac2_crc32": p4_cand["parent_ac2_crc32"],
    "nest_ac2_crc32": p4_cand["nest_ac2_crc32"],
    "allocs_before": p4_cand["allocs_before"],
    "allocs_after": p4_cand["allocs_after"],
    "release_cuda_refused": p4_cand["release_cuda_refused"],
}
print(f"  [P4 12x warm]     ctrl={p4_sum['ctrl_total_wall_s']:.3f}s -> cand={p4_sum['cand_total_wall_s']:.3f}s "
      f"({p4_sum['speedup_vs_ctrl']:.2f}x, vsSerial={p4_sum['speedup_vs_serial']}x) "
      f"crc=({p4_sum['parent_ac2_crc32']},{p4_sum['nest_ac2_crc32']})")
summary["p4_serve_12x"] = p4_sum
json.dump(summary, open(f"{logd}/paired_abba_summary.json", "w"), indent=2)
os.remove(sh_path)
PY

# 7. Strict JSON verification & atomic gate.json write
echo "[m6-gate] Step 7: Strict JSON verification & atomic gate.json"
python3 - "$OUT" "$HEAD_SHA" "$DIRTY" "$DETACHED" "$CTRL_SHA" "$ORACLE_SHA" "$RUNS" <<'PY'
import json, math, os, re, sys, time
out, sha, dirty_s, det_s, ctrl, osha, runs = (
    sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6], int(sys.argv[7])
)
dirty = (dirty_s == "true")
detached = (det_s == "1")
logd = os.path.join(out, "json")

def _strict_float(s):
    v = float(s)
    if not math.isfinite(v):
        raise ValueError(f"non-finite float: {s}")
    return v
def _strict_const(s):
    raise ValueError(f"disallowed JSON constant: {s}")
def _no_dup(pairs):
    d = {}
    for k, v in pairs:
        if k in d:
            raise ValueError(f"duplicate JSON key: {k!r}")
        d[k] = v
    return d
def load_strict(path):
    txt = open(path, encoding="utf-8").read()
    if not txt.strip():
        raise ValueError(f"empty JSON: {path}")
    return json.loads(txt, parse_float=_strict_float, parse_constant=_strict_const, object_pairs_hook=_no_dup)

def is_int(x):
    return type(x) is int

checks = {}
def rec(name, ok, detail=None):
    checks[name] = {"pass": bool(ok), "detail": detail}
    if not ok:
        raise AssertionError(f"gate check FAILED: {name} ({detail})")

rec("detached_clean_dirty_false", (not detached) or (dirty is False), {"detached": detached, "dirty": dirty})

# CTest logs
for label in ("cpu", "cuda"):
    txt = open(f"{logd}/ctest_{label}.log", encoding="utf-8").read()
    m = re.search(r"100% tests passed(?:, 0 tests failed)? out of (\d+)", txt)
    n = int(m.group(1)) if m else 0
    rec(f"ctest_{label}", m is not None and n >= 22, {"passed": n})

# Release audit
aud = load_strict(f"{logd}/audit_release.json")
rec("audit_release", aud.get("ok") is True and aud.get("failures") == [], {
    t: {
        "ok": aud["targets"][t]["ok"],
        "ptx": aud["targets"][t]["ptx"]["ptx_files"],
        "spills": aud["targets"][t]["resources"]["spill_kernels"],
        "fast_fp64": aud["targets"][t]["sass"]["fast_fp64_insns"],
    } for t in ("rel_strict", "rel_prod", "val_strict", "val_prod")
})
for t in ("rel_strict", "rel_prod"):
    assert is_int(aud["targets"][t]["ptx"]["ptx_files"]) and aud["targets"][t]["ptx"]["ptx_files"] == 0
    assert is_int(aud["targets"][t]["resources"]["spill_kernels"]) and aud["targets"][t]["resources"]["spill_kernels"] == 0
    assert aud["targets"][t]["checks"]["zero_kmut1_kernels"] is True

# sm_61 & sm_120 regs + card literals
sm61 = load_strict(f"{logd}/sm61_regs.json")
sm120 = load_strict(f"{logd}/sm120_regs.json")
rec("sm61_regs_and_0_card_literals", sm61["card_literals"] == [] and len(sm61["strict"]) == 18 and len(sm61["prod"]) == 18,
    {"strict_level_max": max(r["reg"] for r in sm61["strict"] if r["variant"] != "Flat" and r["kernel"] == "level"),
     "prod_level_max": max(r["reg"] for r in sm61["prod"] if r["variant"] != "Flat" and r["kernel"] == "level")})
rec("sm120_0_spills", len(sm120["strict"]) == 18 and len(sm120["prod"]) == 18,
    {"strict_max": max(r["reg"] for r in sm120["strict"] if r["variant"] != "Flat"),
     "prod_max": max(r["reg"] for r in sm120["prod"] if r["variant"] != "Flat")})

# m1pos_speed_test, m1pos_speed_a1 & racecheck
for prof in ("strict", "prod"):
    st = load_strict(f"{logd}/speed_test_{prof}.json")
    rec(f"speed_test_{prof}", st.get("ok") is True and is_int(st.get("checks")) and st["checks"] == 5, st)
    rtxt = open(f"{logd}/racecheck_{prof}.log", encoding="utf-8").read()
    jlines = [ln.strip() for ln in rtxt.splitlines() if ln.strip().startswith("{") and ln.strip().endswith("}")]
    rc_json = json.loads(jlines[-1], parse_float=_strict_float, parse_constant=_strict_const, object_pairs_hook=_no_dup) if jlines else {}
    zero_haz = ("RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)" in rtxt)
    rec(f"racecheck_{prof}", zero_haz and rc_json.get("ok") is True and is_int(rc_json.get("checks")) and rc_json["checks"] == 5,
        {"zero_hazards": zero_haz, "test": rc_json})
sa1 = load_strict(f"{logd}/speed_a1.json")
rec("speed_a1_unequal_occupancy",
    sa1.get("ok") is True and is_int(sa1.get("a1_unequal_occupancy_checks")) and sa1["a1_unequal_occupancy_checks"] == 8, sa1)

# m1pos_vram R1
vram = load_strict(f"{logd}/m1pos_vram.json")
vram_ok = (vram.get("ok") is True and is_int(vram.get("budget_bytes")) and vram["budget_bytes"] == 7200000000)
for k in ("dcta_36x32", "dcta_36x31"):
    e = vram[k]
    vram_ok = vram_ok and (e.get("ok") is True and e.get("stored_qtl2") is False and e.get("smem_tile") is True
                           and is_int(e.get("arena_bytes")) and e["arena_bytes"] <= 7200000000
                           and is_int(e.get("qtl2_diffs")) and e["qtl2_diffs"] == 0)
rec("r1_m1pos_vram", vram_ok, {"36x32_gb": vram["dcta_36x32"]["arena_gb"], "36x31_gb": vram["dcta_36x31"]["arena_gb"]})

# V2 lockstep & Hosted V3 strict + prod F1
lck_crc = {}
for c in ("haringvliet01", "canairy_parent", "canairy_nest"):
    for suf in ("v2_levels_stored", "v2_cpu", "v2_levels_otf", "v2_graph", "v2_coop", "v2_queue_cta", "v2_queue_warp", "v2_resync", "v2_b8"):
        d = load_strict(f"{logd}/{c}_{suf}.json")
        ok = (d.get("ok") is True and d.get("finish_ok") is True
              and is_int(d.get("sweep_ac2_diffs")) and d["sweep_ac2_diffs"] == 0
              and is_int(d.get("sweep_compda_diffs")) and d["sweep_compda_diffs"] == 0
              and is_int(d.get("iter_conv_diffs")) and d["iter_conv_diffs"] == 0
              and is_int(d.get("final_ac2_diffs")) and d["final_ac2_diffs"] == 0
              and is_int(d.get("final_compda_diffs")) and d["final_compda_diffs"] == 0
              and is_int(d.get("nonfinite")) and d["nonfinite"] == 0
              and is_int(d.get("heap_news_in_loop")) and d["heap_news_in_loop"] == 0)
        if suf == "v2_levels_stored":
            ok = ok and (d.get("stored_qtl2") is True)
            lck_crc[c] = d["final_ac2_crc32"]
        elif suf == "v2_levels_otf":
            ok = ok and (d.get("stored_qtl2") is False) and (d["final_ac2_crc32"] == lck_crc[c])
        elif suf == "v2_b8":
            ok = ok and is_int(d.get("batch_mismatch")) and d["batch_mismatch"] == 0 \
                    and is_int(d.get("inactive_touched")) and d["inactive_touched"] == 0 \
                    and (d["final_ac2_crc32"] == lck_crc[c])
        else:
            ok = ok and (d["final_ac2_crc32"] == lck_crc[c])
        rec(f"{c}.{suf}", ok, {"crc": d.get("final_ac2_crc32"), "stored_qtl2": d.get("stored_qtl2")})
    pd = load_strict(f"{logd}/{c}_v2_prod.json")
    rec(f"{c}.v2_prod_diag", pd.get("finish_ok") is True and is_int(pd.get("nonfinite")) and pd["nonfinite"] == 0,
        {"max_hs_abs": pd.get("max_hs_abs"), "max_ac2_abs": pd.get("max_ac2_abs"), "nonfinite": pd.get("nonfinite")})
    v3c = load_strict(f"{logd}/{c}_v3_strict_cmp.json")
    rec(f"{c}.v3_strict_cmp", v3c.get("ok") is True and v3c.get("problems") == [] and v3c.get("backends") == ["cuda"],
        {"identical": v3c.get("identical"), "iterations": v3c.get("iterations")})
    v3s = load_strict(f"{logd}/{c}_v3_strict_swgcmp.json")
    rec(f"{c}.v3_strict_swgcmp", v3s.get("verdict") == "PASS" and is_int(v3s.get("fields_failed")) and v3s["fields_failed"] == 0,
        {"fields": v3s.get("fields_compared")})
    v3ph = load_strict(f"{logd}/{c}_v3_prod_hot_swgcmp.json")
    rec(f"{c}.v3_prod_hot_swgcmp", v3ph.get("verdict") == "PASS" and v3ph.get("nonfinite") == {"reference": 0, "candidate": 0},
        {"worst": v3ph.get("worst")})
har_rd = load_strict(f"{logd}/haringvliet01_v3_prod_rundir_swgcmp.json")
rec("haringvliet01.v3_prod_rundir_swgcmp",
    har_rd.get("verdict") == "PASS" and har_rd.get("nonfinite") == {"reference": 0, "candidate": 0},
    {"fields": har_rd.get("fields_compared"), "failed": har_rd.get("fields_failed")})

# --profile-iter smoke CRC matches canairy_parent lockstep
pi = load_strict(f"{logd}/profile_iter_smoke.json")
rec("profile_iter_smoke", pi.get("ok") is True and is_int(pi.get("profile_iter")) and pi["profile_iter"] == 2
    and pi.get("stored_qtl2") is True and pi.get("case_ac2_crc32") == [lck_crc["canairy_parent"]],
    {"crc": pi.get("case_ac2_crc32")})

# ADDDIS & SWLTA
wsp = load_strict(f"{logd}/wc_adddis_strict_prep.json")
wss = load_strict(f"{logd}/wc_adddis_strict_ser.json")
wpp = load_strict(f"{logd}/wc_adddis_prod_prep.json")
wps = load_strict(f"{logd}/wc_adddis_prod_ser.json")
rec("m1b_wind_cap.adddis",
    wsp.get("ok") is True and wss.get("ok") is True and wsp["final_ac2_crc32"] == wss["final_ac2_crc32"]
    and wpp.get("finish_ok") is True and wps.get("finish_ok") is True
    and is_int(wpp.get("nonfinite")) and wpp["nonfinite"] == 0
    and wpp["final_ac2_crc32"] == wps["final_ac2_crc32"],
    {"strict_crc": wsp["final_ac2_crc32"], "prod_crc": wpp["final_ac2_crc32"]})
lta = load_strict(f"{logd}/lta_v2_strict.json")
rec("m1b_nl_triad_lta.v2", lta.get("ok") is True and is_int(lta.get("final_ac2_diffs")) and lta["final_ac2_diffs"] == 0,
    {"crc": lta["final_ac2_crc32"]})

# Paired AB/BA + P4 + release bench CRC parity vs lockstep
paired = load_strict(f"{logd}/paired_abba_summary.json")
preflight = load_strict(f"{logd}/gpu_idle_preflight.json")
for tag, cname in (("p1_har_strict", "haringvliet01"), ("p1_cp_strict", "canairy_parent"), ("p1_cn_strict", "canairy_nest")):
    rec(f"paired_crc_eq_lockstep.{tag}",
        paired[tag]["strict_crc_match"] is True and paired[tag]["cand_case_ac2_crc32"] == [lck_crc[cname]],
        {"bench": paired[tag]["cand_case_ac2_crc32"], "lockstep": lck_crc[cname]})
p4 = paired["p4_serve_12x"]
rec("p4_serve_12x_crc_and_zero_alloc",
    p4["parent_ac2_crc32"] == lck_crc["canairy_parent"] and p4["nest_ac2_crc32"] == lck_crc["canairy_nest"]
    and is_int(p4["allocs_before"]) and is_int(p4["allocs_after"]) and p4["allocs_before"] == p4["allocs_after"]
    and p4["release_cuda_refused"] is True,
    p4)

doc = {
    "lane": "m6-fullphys-speed",
    "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "commit": sha,
    "dirty": dirty,
    "detached": detached,
    "control_rev": ctrl,
    "oracle_serial_sha256": osha,
    "paired_runs": runs,
    "gpu_idle_preflight": preflight,
    "serial_wall_s": load_strict(f"{logd}/serial_wall.json"),
    "checks_passed": sum(1 for v in checks.values() if v["pass"]),
    "checks_total": len(checks),
    "checks": checks,
    "paired_abba": paired,
    "ok": all(v["pass"] for v in checks.values()),
}
assert doc["ok"] is True
tmp_p = os.path.join(out, "gate.json.tmp")
final_p = os.path.join(out, "gate.json")
with open(tmp_p, "w", encoding="utf-8") as f:
    json.dump(doc, f, indent=2)
os.replace(tmp_p, final_p)
print(f"[m6-gate] PASS ({doc['checks_passed']}/{doc['checks_total']} checks, dirty={doc['dirty']}) -> {final_p}")
PY

if [[ "$KEEP" == 0 ]]; then
  rm -rf -- "$OUT/build" "$OUT/ctrl_build" "$OUT/tmp" "$OUT/caps"
fi
"$ORIG_ROOT/scripts/agent/disk_check.sh"
