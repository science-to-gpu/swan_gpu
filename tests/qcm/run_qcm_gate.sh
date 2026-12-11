#!/usr/bin/env bash
# End-to-end verification gate for lane stage2-qcm-gen4 (M-S2D):
#   1. Frozen pinned-bbd80445 serial SWAN 41.51 oracle verification (3 decks, 9/9 SHA-256, 2x MALLOC_PERTURB_ det,
#      3 branch-sensitivity controls)
#   2. Out-of-tree strict CPU build (-Werror, 0 warnings) + test_qcm_math + test_qcm_cpu (verbatim *.o, 0 bit diffs,
#      29/29 WitnessLane branches, 0 barrier errors) + ctest -R '^qcm_'
#   3. Out-of-tree strict CUDA sm_61 build (-Werror, 0 spills, 0 lmem) + offline sm_120 cubin 0-spill check
#   4. Locked GPU run via scripts/gpu_run.sh: test_qcm_cuda (CTA 32/64/128 + batch=8, 0 bit diffs vs verbatim *.o)
#      + compute-sanitizer --tool memcheck (0 errors) + compute-sanitizer --tool racecheck (0 hazards)
#   5. Live production-path mutant kill proof (identity PASS + 10 real mutants across qcm_fft/qcm_init/qcm/qcm_math
#      all KILLED RED against verbatim *.o)
#   6. Automatic cleanup of all temporary build/oracle dirs (keeps only compact proof JSONs/logs under $SWG_DATA).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
# shellcheck source=../../scripts/host.sh
source "${ROOT}/scripts/host.sh"

LANE="stage2-qcm-gen4"
GPU_LABEL="${SWG_GPU_LABEL:-${LANE}}"
OUT_DIR="${SWG_DATA}/${LANE}"
WORK_DIR="${OUT_DIR}/gate_tmp"
CPU_BUILD="${WORK_DIR}/build_cpu"
CUDA_BUILD="${WORK_DIR}/build_cuda"
ORACLE_DIR="${WORK_DIR}/oracle_runs"
MUT_DIR="${WORK_DIR}/mutants"
mkdir -p "${OUT_DIR}" "${WORK_DIR}" "${ORACLE_DIR}" "${MUT_DIR}"

cleanup() {
  if [[ -n "${WORK_DIR}" && -d "${WORK_DIR}" ]]; then
    rm -rf "${WORK_DIR}"
  fi
}
trap cleanup EXIT

CPUS="${SWG_CPUS:-4,10}"
export LC_ALL=C

# Resolve pinned serial SWAN 41.51 oracle (works in main checkout and any git worktree).
ORACLE_BIN="${SWG_ORACLE_REF:-}"
if [[ -z "${ORACLE_BIN}" ]]; then
  if [[ -x "${ROOT}/oracle/build/serial/swan.exe" ]]; then
    ORACLE_BIN="${ROOT}/oracle/build/serial/swan.exe"
  else
    GIT_COMMON="$(git -C "${ROOT}" rev-parse --git-common-dir 2>/dev/null || true)"
    if [[ -n "${GIT_COMMON}" ]]; then
      if [[ "${GIT_COMMON}" == /* ]]; then
        MAIN_ROOT="$(cd "${GIT_COMMON}/.." && pwd)"
      else
        MAIN_ROOT="$(cd "${ROOT}/${GIT_COMMON}/.." && pwd)"
      fi
      if [[ -x "${MAIN_ROOT}/oracle/build/serial/swan.exe" ]]; then
        ORACLE_BIN="${MAIN_ROOT}/oracle/build/serial/swan.exe"
      fi
    fi
  fi
fi
if [[ -z "${ORACLE_BIN}" || ! -x "${ORACLE_BIN}" ]]; then
  echo "[FAIL] Pinned serial SWAN 41.51 oracle not found (set SWG_ORACLE_REF)" >&2
  exit 2
fi
ORACLE_OBJ_DIR="$(cd "$(dirname "${ORACLE_BIN}")" && pwd)"

echo "=== [${LANE}] Step 1: Pinned serial SWAN 41.51 frozen SHA-256 (9/9) + determinism + branch controls ==="
python3 -I -B "${ROOT}/tests/qcm/verify_oracle.py" \
  --root "${ROOT}" \
  --cases-dir "${ROOT}/tests/cases" \
  --oracle "${ORACLE_BIN}" \
  --work-dir "${ORACLE_DIR}" \
  --cpus "${CPUS}" \
  --json "${OUT_DIR}/gate_oracle.json"

echo "=== [${LANE}] Step 1b: Omission negative-tests (deleted swg_final.hot / .mat hash must fail RED) ==="
python3 -I -B - "${ROOT}" "${ORACLE_BIN}" "${WORK_DIR}/oracle_neg" "${CPUS}" "${OUT_DIR}/gate_oracle_neg.json" <<'PY'
import json
import pathlib
import shutil
import subprocess
import sys

root = pathlib.Path(sys.argv[1])
oracle_bin = sys.argv[2]
neg_root = pathlib.Path(sys.argv[3])
cpus = sys.argv[4]
json_out = pathlib.Path(sys.argv[5])

sys.path.insert(0, str(root / "tests/lib"))
import swg_evidence  # noqa: E402

cases = ["m5_qcm_iqcm1", "m5_qcm_iqcm2", "m5_qcm_gen4"]
omissions = [
    ("omit_hot_hash", "m5_qcm_iqcm1", "swg_final.hot"),
    ("omit_mat_hash", "m5_qcm_iqcm1", "m5_qcm_iqcm1.mat"),
]
records = []
for name, target_case, drop_key in omissions:
    croot = neg_root / name / "cases"
    wroot = neg_root / name / "work"
    if (neg_root / name).exists():
        shutil.rmtree(neg_root / name)
    croot.mkdir(parents=True, exist_ok=True)
    for cname in cases:
        shutil.copytree(root / "tests/cases" / cname, croot / cname)
    cj = croot / target_case / "case.json"
    m = swg_evidence.load_strict(cj)
    assert drop_key in m["reference"]["outputs"], f"{name}: {drop_key} not in reference.outputs"
    del m["reference"]["outputs"][drop_key]
    cj.write_text(json.dumps(m, indent=1) + "\n", encoding="utf-8")

    out_j = neg_root / name / "out.json"
    res = subprocess.run(
        [
            "python3", "-I", "-B", str(root / "tests/qcm/verify_oracle.py"),
            "--root", str(root), "--cases-dir", str(croot),
            "--oracle", oracle_bin, "--work-dir", str(wroot),
            "--cpus", cpus, "--json", str(out_j),
        ],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    assert res.returncode != 0, f"NEGATIVE TEST {name} FAILED TO REJECT omitted {drop_key} (rc=0)!"
    assert drop_key in res.stdout, f"NEGATIVE TEST {name} diagnostic did not name {drop_key}:\n{res.stdout}"
    assert not out_j.exists(), f"NEGATIVE TEST {name} unexpectedly wrote PASS json!"
    diag = res.stdout.strip().splitlines()[-1]
    print(f"  [PASS] omission negative-test '{name}' REJECTED (rc={res.returncode}; {diag})")
    records.append({"name": name, "dropped": drop_key, "rc": res.returncode, "diagnostic": diag})

json_out.write_text(json.dumps({"rejected": len(records), "total": len(omissions), "records": records, "verdict": "PASS"}, indent=2) + "\n", encoding="utf-8")
PY

echo "=== [${LANE}] Step 2: Out-of-tree strict CPU build (-Werror) + verbatim .o tests + ctest ==="
nice -n 19 taskset -c "${CPUS}" cmake -S "${ROOT}" -B "${CPU_BUILD}" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=g++ \
  -DSWG_CUDA=OFF \
  -DSWG_BUILD_HOST=OFF \
  -DSWG_QCM_ORACLE_OBJ_DIR="${ORACLE_OBJ_DIR}"
nice -n 19 taskset -c "${CPUS}" ninja -C "${CPU_BUILD}" -j 2 test_qcm_math test_qcm_cpu
timeout 120 nice -n 19 taskset -c "${CPUS}" "${CPU_BUILD}/tests/qcm/test_qcm_math" --quick --json "${OUT_DIR}/gate_math.json"
timeout 120 nice -n 19 taskset -c "${CPUS}" "${CPU_BUILD}/tests/qcm/test_qcm_cpu" --json "${OUT_DIR}/gate_cpu.json"
timeout 120 nice -n 19 taskset -c "${CPUS}" ctest --test-dir "${CPU_BUILD}" -R '^qcm_' --output-on-failure

echo "=== [${LANE}] Step 3: Out-of-tree strict CUDA sm_${SWG_CUDA_ARCH} build (0 warn, 0 spills, 0 lmem) ==="
nice -n 19 taskset -c "${CPUS}" cmake -S "${ROOT}" -B "${CUDA_BUILD}" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=g++ \
  -DSWG_CUDA=ON \
  -DSWG_CUDA_ARCH="${SWG_CUDA_ARCH}" \
  -DCMAKE_CUDA_COMPILER="${CUDA_HOME}/bin/nvcc" \
  -DCMAKE_CUDA_HOST_COMPILER="${CUDAHOSTCXX}" \
  -DSWG_BUILD_HOST=OFF \
  -DSWG_QCM_ORACLE_OBJ_DIR="${ORACLE_OBJ_DIR}"
nice -n 19 taskset -c "${CPUS}" ninja -C "${CUDA_BUILD}" -j 2 test_qcm_cuda

echo "=== [${LANE}] Step 4: Offline sm_120 cubin 0-spill / 0-lmem portability check ==="
nice -n 19 taskset -c "${CPUS}" "${CUDA_HOME}/bin/nvcc" -ccbin="${CUDAHOSTCXX}" \
  -I"${ROOT}/src" -I"${ROOT}/tests/qcm" -O3 -DNDEBUG -std=c++17 \
  --generate-code arch=compute_120,code=sm_120 -cubin \
  --fmad=false -Werror all-warnings \
  -Xcompiler=-Wall,-Wextra,-Werror,-ffp-contract=off \
  -Xptxas -warn-spills,-warn-lmem-usage,-Werror,-v \
  -x cu "${ROOT}/tests/qcm/test_qcm_cuda.cu" \
  -o "${WORK_DIR}/test_qcm_sm120.cubin" > "${OUT_DIR}/sm120_check.log" 2>&1
echo "  [PASS] sm_120 cubin compiled with 0 warnings, 0 spills, 0 lmem (${OUT_DIR}/sm120_check.log)"

echo "=== [${LANE}] Step 5: Live production-path mutant kill proof (identity PASS + 10 mutants KILLED RED) ==="
python3 -I -B - "${ROOT}" "${CPU_BUILD}" "${MUT_DIR}" "${CPUS}" "${OUT_DIR}/gate_mutants.json" <<'PY'
import json
import pathlib
import shutil
import subprocess
import sys

root = pathlib.Path(sys.argv[1])
cpu_build = pathlib.Path(sys.argv[2])
mut_dir = pathlib.Path(sys.argv[3])
cpus = sys.argv[4]
json_out = pathlib.Path(sys.argv[5])

bridge_o = cpu_build / "tests/qcm/qcm_ref_bridge.o"
ref_a = cpu_build / "tests/qcm/libqcm_swanref.a"

mutants = [
    ("identity_control", False, None, None, None),
    ("fft_twiddle_sign", True, "qcm_fft.h",
     "return kFwd ? A(M(w1, dr), M(w2, di)) : S(M(w1, dr), M(w2, di));",
     "return kFwd ? S(M(w1, dr), M(w2, di)) : A(M(w1, dr), M(w2, di));"),
    ("dft_sig_mod_sign", True, "qcm.h",
     "r = static_cast<double>(S(sig, sigp));",
     "r = static_cast<double>(A(sig, sigp));"),
    ("uft_rot_sign", True, "qcm.h",
     "real uu = A(M(u, c.cosvc), M(v, c.sinvc));",
     "real uu = S(M(u, c.cosvc), M(v, c.sinvc));"),
    ("wig_propsl2_coeff", True, "qcm.h",
     "gx = A(M(M(real(0.5f), p.rdx[0]), S(w5, w2)), M(M(real(0.5f), p.rdx[1]), S(w4, w3)));",
     "gx = A(M(M(real(0.25f), p.rdx[0]), S(w5, w2)), M(M(real(0.5f), p.rdx[1]), S(w4, w3)));"),
    ("scat_conv_sign", True, "qcm.h",
     "ctb = plus ? A(fac, ctb) : S(ctb, fac);",
     "ctb = plus ? S(ctb, fac) : A(fac, ctb);"),
    ("bdiss_half_lag", True, "qcm.h",
     "const real hx = M(real(0.5f), c.xpd[ixd - 1]);",
     "const real hx = M(real(0.25f), c.xpd[ixd - 1]);"),
    ("varchk_rescale_099", True, "qcm.h",
     "if (v > real(0)) wk.disqc[t] = M(v, real(0.99f));",
     "if (v > real(0)) wk.disqc[t] = M(v, real(0.95f));"),
    ("filqcm_drop_memq", True, "qcm.h",
     "imatra[o] = A(imatra[o], memq[o]);",
     "imatra[o] = S(imatra[o], memq[o]);"),
    ("qcsource_gen4_reset", True, "qcm.h",
     "ss.temp1 = 0.0;\n        ss.temp2 = 0.0;",
     "ss.temp1 = ss.temp1;\n        ss.temp2 = ss.temp2;"),
    ("swqcinit_dkx_rfac", True, "qcm_init.h",
     "dkx = sdev / rfac;",
     "dkx = sdev / (rfac + real(0.25f));"),
]

records = []
killed = 0
total_mut = 0
for name, expect_fail, hdr, old, new in mutants:
    inc = mut_dir / name
    dst_qcm = inc / "phys/qcm"
    if inc.exists():
        shutil.rmtree(inc)
    shutil.copytree(root / "src/phys/qcm", dst_qcm)
    if hdr is not None:
        p = dst_qcm / hdr
        txt = p.read_text(encoding="utf-8")
        assert old in txt, f"mutant {name}: target snippet not found in {hdr}"
        p.write_text(txt.replace(old, new, 1), encoding="utf-8")
    exe = mut_dir / f"test_mut_{name}"
    cmd = [
        "nice", "-n", "19", "taskset", "-c", cpus, "g++",
        "-std=c++17", "-O2", f"-I{inc}", f"-I{root / 'src'}", f"-I{root / 'tests/qcm'}",
        "-Wall", "-Wextra", "-Wpedantic", "-Wshadow", "-Wconversion", "-Wsign-conversion", "-Werror",
        "-ffp-contract=off", "-fno-fast-math",
        str(root / "tests/qcm/test_qcm_cpu.cpp"), str(bridge_o), str(ref_a), "-lgfortran", "-lm",
        "-o", str(exe),
    ]
    c_res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert c_res.returncode == 0, f"mutant {name} failed to compile:\n{c_res.stdout}"
    r_res = subprocess.run(
        ["timeout", "60", "nice", "-n", "19", "taskset", "-c", cpus, str(exe)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    first_fail = next((ln.strip() for ln in r_res.stdout.splitlines() if "[FAIL]" in ln), "")
    if expect_fail:
        total_mut += 1
        assert r_res.returncode != 0, f"MUTANT {name} SURVIVED (rc=0)!"
        killed += 1
        print(f"  [PASS] mutant '{name}' KILLED (rc={r_res.returncode}; {first_fail})")
    else:
        assert r_res.returncode == 0, f"IDENTITY CONTROL FAILED (rc={r_res.returncode})!\n{r_res.stdout[-500:]}"
        print(f"  [PASS] identity control '{name}' PASSED (rc=0)")
    records.append({
        "name": name,
        "expect_fail": expect_fail,
        "rc": r_res.returncode,
        "first_fail": first_fail,
    })

json_out.write_text(json.dumps({
    "mutants_killed": killed,
    "mutants_total": total_mut,
    "identity_passed": True,
    "records": records,
    "verdict": "PASS" if killed == total_mut else "FAIL",
}, indent=2) + "\n", encoding="utf-8")
PY

echo "=== [${LANE}] Step 6: Locked GPU run (test_qcm_cuda + compute-sanitizer memcheck & racecheck) ==="
"${ROOT}/scripts/gpu_run.sh" --label "${GPU_LABEL}" --timeout 300 -- bash -c "
  set -euo pipefail
  echo '--- [GPU 1/3] test_qcm_cuda (CTA 32/64/128 + batch=8, verbatim *.o 0-bit-diff) ---'
  '${CUDA_BUILD}/tests/qcm/test_qcm_cuda' --json '${OUT_DIR}/gate_cuda.json'
  echo '--- [GPU 2/3] compute-sanitizer --tool memcheck ---'
  '${CUDA_HOME}/bin/compute-sanitizer' --tool memcheck --error-exitcode 1 \
    '${CUDA_BUILD}/tests/qcm/test_qcm_cuda' --quick 2>&1 | tee '${OUT_DIR}/sanitizer_memcheck.log'
  echo '--- [GPU 3/3] compute-sanitizer --tool racecheck ---'
  '${CUDA_HOME}/bin/compute-sanitizer' --tool racecheck --error-exitcode 1 \
    '${CUDA_BUILD}/tests/qcm/test_qcm_cuda' --quick 2>&1 | tee '${OUT_DIR}/sanitizer_racecheck.log'
"

echo "=== [${LANE}] ALL GATE STEPS PASSED ==="
