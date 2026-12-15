#!/usr/bin/env bash
# Pre-registered end-to-end gate for Lane B (xnl-hoist-wire, ADR-0008).
# Runs CPU + CUDA E1 shadow & 0-bit-diff proofs vs pinned SWAN 41.51 bbd80445,
# refusal matrix on BOTH strict & prod, 4 crown mutant kills, M1-POS kSmemMemnl4
# B=1 & B=4/8 mixed batch (G=B, active_cases[], VRAM refusal), sm_61 & sm_120
# register/spill non-regression on IQUAD=0/2, release audit, Haringvliet IQUAD=2
# 0-bit-diff non-regression, and compute-sanitizer memcheck/racecheck 0/0.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
source "$ROOT/scripts/host.sh"

export SWG_CPUS="${SWG_CPUS:-2,3,8,9}"
export SWG_ORACLE_REF="${SWG_ORACLE_REF:-${SWG_ROOT_MAIN:-$ROOT}/oracle/build/serial/swan.exe}"

BUILD_CUDA="$ROOT/build/cuda"
SCRATCH="${SWG_DATA}/xnl-hoist-wire"
FIX_DIR="$SCRATCH/fixtures"
BIN_DIR="$SCRATCH/bin"
LOG_DIR="$SCRATCH/logs"
mkdir -p "$FIX_DIR" "$BIN_DIR" "$LOG_DIR"

CXX="${CXX:-g++}"
NVCC="$(command -v nvcc)"
CUDA_LIB_DIR="$(dirname "$NVCC")/../lib64"
CUDA_INC_DIR="$(dirname "$NVCC")/../include"

echo "=== [1/7] Compiling standalone test_xnl_hoist (strict, val, prod) against build/cuda ==="
CXXFLAGS="-O3 -DNDEBUG -std=c++17 -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion -Werror -ffp-contract=off -fno-fast-math -I$ROOT/src -I$CUDA_INC_DIR"
LDFLAGS="-L$CUDA_LIB_DIR -Wl,-rpath,$CUDA_LIB_DIR -lcudart -lpthread -ldl -lm"

nice -n 19 taskset -c "$SWG_CPUS" "$CXX" $CXXFLAGS \
  -DSWG_XNL_HOIST_TEST_MUTANTS=0 -DSWG_XNL_HOIST_TEST_PROD=0 -DSWG_XNL_HOIST_NO_S2=0 -DSWG_XNL_HOIST_HAS_CUDA=1 \
  "$ROOT/tests/xnl_hoist/test_xnl_hoist.cpp" \
  "$BUILD_CUDA/libswgs2.a" "$BUILD_CUDA/libswgcore.a" $LDFLAGS \
  -o "$BIN_DIR/test_xnl_hoist"

nice -n 19 taskset -c "$SWG_CPUS" "$CXX" $CXXFLAGS \
  -DSWG_XNL_HOIST_TEST_MUTANTS=1 -DSWG_XNL_HOIST_TEST_PROD=0 -DSWG_XNL_HOIST_NO_S2=0 -DSWG_XNL_HOIST_HAS_CUDA=1 \
  "$ROOT/tests/xnl_hoist/test_xnl_hoist.cpp" \
  "$BUILD_CUDA/libswgs2_val.a" \
  -Wl,--whole-archive "$BUILD_CUDA/libswg_m1pos_val.a" -Wl,--no-whole-archive \
  "$BUILD_CUDA/libswgcore_val.a" $LDFLAGS \
  -o "$BIN_DIR/test_xnl_hoist_val"

nice -n 19 taskset -c "$SWG_CPUS" "$CXX" $CXXFLAGS \
  -DSWG_XNL_HOIST_TEST_MUTANTS=0 -DSWG_XNL_HOIST_TEST_PROD=1 -DSWG_XNL_HOIST_NO_S2=1 -DSWG_XNL_HOIST_HAS_CUDA=1 \
  "$ROOT/tests/xnl_hoist/test_xnl_hoist.cpp" \
  "$BUILD_CUDA/libswgcore_prod.a" $LDFLAGS \
  -o "$BIN_DIR/test_xnl_hoist_prod"

echo "=== [2/7] Unit & Refusal Matrix (strict + val + prod) ==="
nice -n 19 taskset -c "$SWG_CPUS" "$BIN_DIR/test_xnl_hoist" --unit
nice -n 19 taskset -c "$SWG_CPUS" "$BIN_DIR/test_xnl_hoist_val" --unit
nice -n 19 taskset -c "$SWG_CPUS" "$BIN_DIR/test_xnl_hoist_prod" --unit

echo "=== [3/7] Offline sm_61 & sm_120 Register / Spill Audit + Release DSO Audit ==="
if [[ "${SWG_REUSE_PTXAS:-0}" != "1" ]]; then
  for ARCH in sm_61 sm_120; do
    echo "--- nvcc -arch=$ARCH s2_exec_cuda.cu ---"
    nice -n 19 taskset -c "$SWG_CPUS" "$NVCC" -std=c++17 -O3 --fmad=false -Wno-deprecated-gpu-targets \
      -arch="$ARCH" -cubin -DSWG_CUDA=1 -DSWG_S2_MUTANTS=0 \
      -Xptxas=-warn-spills,-warn-lmem-usage,-Werror,-v \
      -Xcompiler=-Wall,-Wextra,-Werror,-Wno-unknown-pragmas \
      -I"$ROOT/src" "$ROOT/src/s2/s2_exec_cuda.cu" -o "$SCRATCH/s2_${ARCH}.cubin" \
      2> "$LOG_DIR/ptxas_s2_${ARCH}.log"
    rm -f -- "$SCRATCH/s2_${ARCH}.cubin"

    echo "--- nvcc -arch=$ARCH m1pos_exec_cuda.cu ---"
    nice -n 19 taskset -c "$SWG_CPUS" "$NVCC" -std=c++17 -O3 --fmad=false -Wno-deprecated-gpu-targets \
      -arch="$ARCH" -cubin -DSWG_CUDA=1 -DSWG_M1POS_MUTANTS=0 \
      -Xptxas=-warn-spills,-warn-lmem-usage,-Werror,-v \
      -Xcompiler=-Wall,-Wextra,-Werror,-Wno-unknown-pragmas \
      -I"$ROOT/src" "$ROOT/src/point/m1pos_exec_cuda.cu" -o "$SCRATCH/m1pos_${ARCH}.cubin" \
      2> "$LOG_DIR/ptxas_m1pos_${ARCH}.log"
    rm -f -- "$SCRATCH/m1pos_${ARCH}.cubin"
  done
fi

python3 -I -B - "$LOG_DIR/ptxas_s2_sm_61.log" "$LOG_DIR/ptxas_s2_sm_120.log" \
  "$LOG_DIR/ptxas_m1pos_sm_61.log" "$LOG_DIR/ptxas_m1pos_sm_120.log" <<'PY'
import re, sys
for path in sys.argv[1:]:
    txt = open(path, "r", encoding="utf-8", errors="replace").read()
    spills = [int(x) for x in re.findall(r"(\d+) bytes spill", txt)]
    assert all(s == 0 for s in spills), f"nonzero register spill in {path}: {spills}"
    if "ptxas_m1pos_" not in path:
        print(f"[ptxas] {path}: spills=0 (all {len(spills)} spill fields == 0)")
        continue
    cur = None
    regs = {}
    for line in txt.splitlines():
        m = re.search(r"Compiling entry function '([^']+)'", line)
        if m:
            cur = m.group(1)
        m2 = re.search(r"Used (\d+) registers", line)
        if m2 and cur:
            regs[cur] = int(m2.group(1))
    nodia = [r for k, r in regs.items() if "12level_kernel" in k and "M1PosModeE0" in k and "13M1FastVariantE2" in k]
    dia = [r for k, r in regs.items() if "12level_kernel" in k and "M1PosModeE0" in k and "13M1FastVariantE1" in k]
    memnl4 = [r for k, r in regs.items() if "12level_kernel" in k and "M1PosModeE0" in k and "13M1FastVariantE3" in k]
    assert nodia, f"missing kSmemNoDia level_kernel in {path}"
    assert dia, f"missing kSmemDia level_kernel in {path}"
    assert memnl4, f"missing kSmemMemnl4 level_kernel in {path}"
    print(f"[ptxas] {path}: kSmemNoDia={nodia}, kSmemDia={dia}, kSmemMemnl4={memnl4}, spills=0")
    if "sm_61" in path:
        assert max(nodia) <= 95, f"sm_61 kSmemNoDia reg regression: {max(nodia)} > 95"
        assert max(dia) <= 96, f"sm_61 kSmemDia reg regression: {max(dia)} > 96"
        assert max(memnl4) <= 96, f"sm_61 kSmemMemnl4 regs too high: {max(memnl4)} > 96"
    else:
        assert max(memnl4) <= max(nodia) + 4, f"sm_120 kSmemMemnl4 regs unexpectedly high: {memnl4} vs {nodia}"
PY

python3 -I -B "$ROOT/tests/m1pos/audit_release.py" --build-cuda "$BUILD_CUDA"

echo "=== [4/7] Generating Oracle Fixtures (pinned bbd80445) ==="
nice -n 19 taskset -c "$SWG_CPUS" python3 -I -B "$ROOT/tests/xnl_hoist/mk_hoist_fixtures.py" \
  --work-dir "$FIX_DIR" --swangpu "$BUILD_CUDA/val/host/swangpu" --oracle "$SWG_ORACLE_REF"

echo "=== [5/7] Running E1 CPU + CUDA Shadow, Bit-Identity, Permutations, Hook, Mutants & M1-POS Batch ==="
cat > "$BIN_DIR/run_e1.py" <<'PY'
import json, os, subprocess, sys

manifest = json.load(open(sys.argv[1], "r", encoding="utf-8"))
bin_rel, bin_val, log_dir = sys.argv[2], sys.argv[3], sys.argv[4]

results = {"oracle_sha256": manifest["oracle_sha256"], "s2": [], "m1pos": []}

for sc in manifest["s2_cases"]:
    name = sc["name"]
    cap_csv = ",".join(sc["caps"])
    jout = os.path.join(log_dir, f"s2_{name}.json")
    cmd = [bin_rel, "--s2-capsule", cap_csv, "--hot", sc["hot"], "--cuda", "--shadow", "--json", jout]
    if sc.get("perms", 0) > 0:
        cmd += ["--perms", str(sc["perms"])]
    if sc.get("expect_emax"):
        cmd += ["--expect-emax"]
    if sc.get("expect_ursell_skip"):
        cmd += ["--expect-ursell-skip"]
    if sc.get("expect_inlevel"):
        cmd += ["--expect-inlevel"]
    if sc.get("test_hook"):
        cmd += ["--test-hook"]
    print(f"[S2] {name} ...", flush=True)
    subprocess.run(cmd, check=True)
    rec = json.load(open(jout, "r", encoding="utf-8"))
    rec["name"] = name
    results["s2"].append(rec)

    if sc.get("test_mutants"):
        mcmd = [bin_val, "--s2-capsule", cap_csv, "--hot", sc["hot"], "--cuda", "--shadow", "--test-mutants"]
        if sc.get("expect_emax"):
            mcmd += ["--expect-emax"]
        print(f"[S2-MUT] {name} ...", flush=True)
        subprocess.run(mcmd, check=True)

for mc in manifest["m1pos_cases"]:
    name = mc["name"]
    jout = os.path.join(log_dir, f"m1pos_{name}.json")
    cmd = [bin_rel, "--m1pos-capsule", mc["caps"][0], "--hot", mc["hot"], "--cuda",
           "--batch", str(mc.get("batch", 1)), "--json", jout]
    if mc.get("g_eq_b"):
        cmd += ["--g-eq-b"]
    if mc.get("test_vram_refusal"):
        cmd += ["--test-vram-refusal"]
    print(f"[M1-POS] {name} ...", flush=True)
    subprocess.run(cmd, check=True)
    rec = json.load(open(jout, "r", encoding="utf-8"))
    rec["name"] = name
    results["m1pos"].append(rec)

    if mc.get("test_mutants"):
        mcmd = [bin_val, "--m1pos-capsule", mc["caps"][0], "--hot", mc["hot"], "--cuda", "--test-mutants"]
        print(f"[M1-POS-MUT] {name} ...", flush=True)
        subprocess.run(mcmd, check=True)

with open(os.path.join(log_dir, "e1_results.json"), "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)
print("[E1] ALL S2 + M1-POS CPU+CUDA checks & mutant kills PASSED!")
PY
setsid -w "$ROOT/scripts/gpu_run.sh" --label xnl-hoist-wire -- \
  python3 -I -B "$BIN_DIR/run_e1.py" "$FIX_DIR/manifest.json" "$BIN_DIR/test_xnl_hoist" "$BIN_DIR/test_xnl_hoist_val" "$LOG_DIR" < /dev/null

echo "=== [6/7] Haringvliet IQUAD=2 M1-POS Non-Regression ==="
HAR_DIR="$FIX_DIR/harin_nonreg"
mkdir -p "$HAR_DIR/cap"
python3 -I -B - "$ROOT" "$HAR_DIR" "$BUILD_CUDA/val/host/swangpu" <<'PY'
import json, os, shutil, subprocess, sys
root, dst, swangpu = sys.argv[1], sys.argv[2], sys.argv[3]
cdir = os.path.join(root, "tests", "cases", "haringvliet01")
cj = json.load(open(os.path.join(cdir, "case.json"), "r", encoding="utf-8"))
for inp in cj["inputs"]:
    shutil.copy2(os.path.join(root, inp["src"]), os.path.join(dst, inp["name"]))
shutil.copy2(os.path.join(cdir, cj["deck"]), os.path.join(dst, "INPUT"))
env = dict(os.environ)
env["SWG_BACKEND"] = "cpu"
env["SWG_CAPSULE"] = os.path.join(dst, "cap", "pre")
env["SWG_CAPSULE_MAX"] = "4"
subprocess.run([swangpu], cwd=dst, env=env, check=True)
PY
setsid -w "$ROOT/scripts/gpu_run.sh" --label xnl-hoist-wire -- \
  "$BUILD_CUDA/m1pos_lockstep" "$HAR_DIR/cap/pre.0001.swgc" --backend cuda --mapping cta --executor levels --json "$LOG_DIR/harin_lockstep.json" < /dev/null

echo "=== [7/7] compute-sanitizer memcheck & racecheck (0/0 errors) ==="
SAN="$(command -v compute-sanitizer)"
setsid -w "$ROOT/scripts/gpu_run.sh" --label xnl-hoist-wire -- bash -c "
  set -euo pipefail
  '$SAN' --tool memcheck --error-exitcode=1 '$BIN_DIR/test_xnl_hoist' \
    --s2-capsule '$FIX_DIR/m5_xnl_wrt53/cap/pre.0001.swgc' --hot '$FIX_DIR/m5_xnl_wrt53/ref_final.hot' --cuda --shadow
  '$SAN' --tool racecheck --error-exitcode=1 '$BIN_DIR/test_xnl_hoist' \
    --s2-capsule '$FIX_DIR/m5_xnl_wrt53/cap/pre.0001.swgc' --hot '$FIX_DIR/m5_xnl_wrt53/ref_final.hot' --cuda --no-shadow
  '$SAN' --tool memcheck --error-exitcode=1 '$BIN_DIR/test_xnl_hoist' \
    --m1pos-capsule '$FIX_DIR/xnl_m1pos_wrt53/cap/pre.0001.swgc' --hot '$FIX_DIR/xnl_m1pos_wrt53/ref_final.hot' --cuda --batch 4 --g-eq-b
  '$SAN' --tool racecheck --error-exitcode=1 '$BIN_DIR/test_xnl_hoist' \
    --m1pos-capsule '$FIX_DIR/xnl_m1pos_wrt53/cap/pre.0001.swgc' --hot '$FIX_DIR/xnl_m1pos_wrt53/ref_final.hot' --cuda --batch 4 --g-eq-b
" < /dev/null

echo "=== Cleanup fixtures & write compact gate.json ==="
rm -rf -- "$FIX_DIR" "$BIN_DIR"
cp "$LOG_DIR/e1_results.json" "$SCRATCH/gate.json"
echo "[GATE PASS] All xnl-hoist-wire gates passed! Receipt -> $SCRATCH/gate.json"
