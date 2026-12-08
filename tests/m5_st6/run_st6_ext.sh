#!/usr/bin/env bash
# Standalone build, verbatim SWAN 41.51 Fortran 0-bit-diff, CUDA sm_61 + sm_120 0-spill,
# 22 built-in + 3 critic ad-hoc production-path mutant, and 15-deck frozen-SHA-256 oracle gate
# for lane m5-src-ext-st6 (SP-F).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
# shellcheck source=../../scripts/host.sh
source "${ROOT}/scripts/host.sh"

LANE="m5-src-ext-st6"
OUT_DIR="${SWG_DATA}/${LANE}"
BUILD_DIR="${OUT_DIR}/build_gate"
ORACLE_DIR="${OUT_DIR}/oracle_runs"
mkdir -p "${OUT_DIR}" "${BUILD_DIR}" "${ORACLE_DIR}"

cleanup() {
  rm -rf "${BUILD_DIR}" "${ORACLE_DIR}"
}
trap cleanup EXIT

CPUS="${SWG_CPUS:-4,10}"
export LC_ALL=C

echo "=== [${LANE}] Step 1: Build verbatim SWAN 41.51 Fortran reference library (pinned -O flags, zero re-transcription) ==="
SWAN_SRC="${ROOT}/external/swan4151/swan4151"
[[ -d "${SWAN_SRC}" ]] || { echo "[FAIL] Pristine SWAN 41.51 source missing at ${SWAN_SRC}"; exit 1; }
FREF_DIR="${BUILD_DIR}/fref"
mkdir -p "${FREF_DIR}"
cp "${SWAN_SRC}/switch.pl" "${FREF_DIR}/"
for f in swmod1.ftn swmod2.ftn m_constants.ftn90 m_fileio.ftn90 serv_xnl4v5.ftn90 mod_xnl4v5.ftn90 \
         SdsBabanin.ftn90 SwanIntgratSpc.ftn90 swancom2.ftn swancom3.ftn swancom4.ftn; do
  cp "${SWAN_SRC}/${f}" "${FREF_DIR}/"
done
awk '/^[[:space:]]*SUBROUTINE KSCIP1/{flag=1} flag{print} flag && /^      END$/{exit}' \
  "${SWAN_SRC}/swanser.ftn" > "${FREF_DIR}/kscip1_verbatim.ftn"

(
  cd "${FREF_DIR}"
  perl switch.pl -unix swmod1.ftn swmod2.ftn m_constants.ftn90 m_fileio.ftn90 serv_xnl4v5.ftn90 \
    mod_xnl4v5.ftn90 SdsBabanin.ftn90 SwanIntgratSpc.ftn90 swancom2.ftn swancom3.ftn swancom4.ftn kscip1_verbatim.ftn
  FF="-O -w -fno-second-underscore -fallow-argument-mismatch"
  FF90="${FF} -ffree-line-length-none"
  for f in swmod1.f swmod2.f; do
    nice -n 19 taskset -c "${CPUS}" gfortran ${FF} -c "$f"
  done
  for f in m_constants.f90 m_fileio.f90 serv_xnl4v5.f90 mod_xnl4v5.f90 SdsBabanin.f90 SwanIntgratSpc.f90; do
    nice -n 19 taskset -c "${CPUS}" gfortran ${FF90} -c "$f"
  done
  for f in kscip1_verbatim.f swancom2.f swancom3.f swancom4.f; do
    nice -n 19 taskset -c "${CPUS}" gfortran ${FF} -c "$f"
  done
  nice -n 19 taskset -c "${CPUS}" gfortran ${FF90} -c "${ROOT}/tests/m5_st6/swan_verbatim_bridge.f90" -o swan_verbatim_bridge.o
  ar rcs "${BUILD_DIR}/libswan_verbatim.a" \
    swmod1.o swmod2.o m_constants.o m_fileio.o serv_xnl4v5.o mod_xnl4v5.o \
    SdsBabanin.o SwanIntgratSpc.o kscip1_verbatim.o swancom2.o swancom3.o swancom4.o swan_verbatim_bridge.o
)

echo "=== [${LANE}] Step 2: Strict CPU build (-Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion -Werror) ==="
nice -n 19 taskset -c "${CPUS}" g++ \
  -std=c++17 -O2 -I"${ROOT}/src" \
  -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion -Werror \
  -ffp-contract=off -fno-fast-math \
  "${ROOT}/tests/m5_st6/test_st6_ext.cpp" \
  "${BUILD_DIR}/libswan_verbatim.a" -lgfortran -lm \
  -o "${BUILD_DIR}/test_st6_ext_cpu"

echo "=== [${LANE}] Step 3: Strict CUDA build (sm_${SWG_CUDA_ARCH}, --fmad=false, 0-spill enforced) ==="
NVCC_HOST_FLAG=()
if [[ -n "${CUDAHOSTCXX:-}" ]]; then
  NVCC_HOST_FLAG=(-ccbin "${CUDAHOSTCXX}")
fi
nice -n 19 taskset -c "${CPUS}" nvcc \
  "${NVCC_HOST_FLAG[@]}" \
  -x cu -std=c++17 -O2 -I"${ROOT}/src" \
  -arch="sm_${SWG_CUDA_ARCH}" \
  --fmad=false -Werror all-warnings \
  -Xcompiler=-Wall,-Wextra,-Wshadow,-Werror,-ffp-contract=off \
  -Xptxas=-warn-spills,-warn-lmem-usage,-Werror \
  -c "${ROOT}/tests/m5_st6/test_st6_ext.cpp" \
  -o "${BUILD_DIR}/test_st6_ext_cuda.o"
nice -n 19 taskset -c "${CPUS}" nvcc \
  "${NVCC_HOST_FLAG[@]}" \
  -arch="sm_${SWG_CUDA_ARCH}" \
  "${BUILD_DIR}/test_st6_ext_cuda.o" \
  "${BUILD_DIR}/libswan_verbatim.a" -lgfortran -lm \
  -o "${BUILD_DIR}/test_st6_ext_cuda"

echo "=== [${LANE}] Step 4: Offline sm_120 0-spill portability check ==="
nice -n 19 taskset -c "${CPUS}" nvcc \
  "${NVCC_HOST_FLAG[@]}" \
  -x cu -std=c++17 -O2 -I"${ROOT}/src" \
  -arch=sm_120 -cubin \
  --fmad=false -Werror all-warnings \
  -Xcompiler=-Wall,-Wextra,-Wshadow,-Werror,-ffp-contract=off \
  -Xptxas=-warn-spills,-warn-lmem-usage,-Werror \
  "${ROOT}/tests/m5_st6/test_st6_ext.cpp" \
  -o "${BUILD_DIR}/test_st6_ext_sm120.cubin"
echo "[PASS] sm_120 cubin: 0 spills, 0 warnings"

echo "=== [${LANE}] Step 5: Execute CPU verbatim-Fortran 0-bit-diff + 22-mutant suite ==="
timeout 120 nice -n 19 taskset -c "${CPUS}" \
  "${BUILD_DIR}/test_st6_ext_cpu" \
  --json "${OUT_DIR}/gate_cpu.json"

echo "=== [${LANE}] Step 6: Execute CUDA 0-bit-diff parity (vs CPU & verbatim SWAN 41.51) via gpu_run.sh ==="
"${ROOT}/scripts/gpu_run.sh" --label "${LANE}" --timeout 120 -- \
  "${BUILD_DIR}/test_st6_ext_cuda" \
  --json "${OUT_DIR}/gate_cuda.json"

echo "=== [${LANE}] Step 7: Critic Ad-Hoc Production-Path Mutant Kill Proof (3 mutants + identity control) ==="
MUT_SRC="${BUILD_DIR}/mut_src"
run_adhoc_mutant() {
  local name="$1"
  local expect_fail="$2"
  local py_patch="$3"
  rm -rf "${MUT_SRC}" && mkdir -p "${MUT_SRC}/phys"
  cp "${ROOT}/src/phys/st6.h" "${ROOT}/src/phys/drag_ext.h" "${ROOT}/src/phys/wcap_ext2.h" "${ROOT}/src/phys/sbot_ext.h" "${MUT_SRC}/phys/"
  python3 -c "${py_patch}" "${MUT_SRC}"
  nice -n 19 taskset -c "${CPUS}" g++ \
    -std=c++17 -O2 -I"${MUT_SRC}" -I"${ROOT}/src" \
    -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion -Werror \
    -ffp-contract=off -fno-fast-math \
    "${ROOT}/tests/m5_st6/test_st6_ext.cpp" \
    "${BUILD_DIR}/libswan_verbatim.a" -lgfortran -lm \
    -o "${BUILD_DIR}/test_mut_${name}"
  local rc=0
  timeout 60 nice -n 19 taskset -c "${CPUS}" "${BUILD_DIR}/test_mut_${name}" > "${BUILD_DIR}/mut_${name}.log" 2>&1 || rc=$?
  if [[ "${expect_fail}" == "1" ]]; then
    if [[ "${rc}" -eq 0 ]]; then
      echo "[FAIL] Ad-hoc production mutant '${name}' SURVIVED (rc=0)!"
      exit 1
    fi
    local first_fail
    first_fail="$(grep -m1 '^FAIL:' "${BUILD_DIR}/mut_${name}.log" || true)"
    echo "  [PASS] Ad-hoc mutant '${name}' KILLED (rc=${rc}; ${first_fail})"
  else
    if [[ "${rc}" -ne 0 ]]; then
      echo "[FAIL] Identity control '${name}' FAILED (rc=${rc})!"
      tail -n 20 "${BUILD_DIR}/mut_${name}.log"
      exit 1
    fi
    echo "  [PASS] Identity control '${name}' PASSED (rc=0)"
  fi
}

run_adhoc_mutant "identity" 0 "pass"
run_adhoc_mutant "swcap8_a1sds_1p1" 1 "import pathlib, sys
p = pathlib.Path(sys.argv[1]) / 'phys/st6.h'
s = p.read_text()
old = 'mul_f(mul_f(c.a1sds, freq[is]), Profile::powf(nd, c.p1sds))'
new = 'mul_f(mul_f(mul_f(c.a1sds, real(1.1f)), freq[is]), Profile::powf(nd, c.p1sds))'
assert old in s; p.write_text(s.replace(old, new, 1))"
run_adhoc_mutant "swcap8_p1sds_plus1" 1 "import pathlib, sys
p = pathlib.Path(sys.argv[1]) / 'phys/st6.h'
s = p.read_text()
old = 'Profile::powf(nd, c.p1sds)'
new = 'Profile::powf(nd, add_f(c.p1sds, real(1.0f)))'
assert old in s; p.write_text(s.replace(old, new, 1))"
run_adhoc_mutant "ibot5_ripple_0055_to_0050" 1 "import pathlib, sys
p = pathlib.Path(sys.argv[1]) / 'phys/sbot_ext.h'
s = p.read_text()
old = 'mul_f(real(0.055f), sub_f(real(1.0f), Profile::powf(real(2.718f)'
new = 'mul_f(real(0.050f), sub_f(real(1.0f), Profile::powf(real(2.718f)'
assert old in s; p.write_text(s.replace(old, new, 1))"

echo "=== [${LANE}] Step 8: Pinned serial SWAN 41.51 frozen SHA-256 verification (6 case.json + 9 variants) ==="
ORACLE_BIN="${SWG_ORACLE_REF:-${ROOT}/oracle/build/serial/swan.exe}"
if [[ ! -x "${ORACLE_BIN}" && -x "${SWG_ROOT_MAIN}/oracle/build/serial/swan.exe" ]]; then
  ORACLE_BIN="${SWG_ROOT_MAIN}/oracle/build/serial/swan.exe"
fi
if [[ ! -x "${ORACLE_BIN}" ]]; then
  echo "[FAIL] Pinned serial SWAN 41.51 oracle executable not found (set SWG_ORACLE_REF)"
  exit 1
fi

python3 - "${ROOT}" "${ORACLE_BIN}" "${ORACLE_DIR}" "${CPUS}" "${OUT_DIR}/gate_oracle.json" <<'PY'
import hashlib, json, pathlib, subprocess, sys

root = pathlib.Path(sys.argv[1])
sys.path.insert(0, str(root / 'tests/lib'))
import swg_evidence  # noqa: E402
oracle_bin = sys.argv[2]
oracle_dir = pathlib.Path(sys.argv[3])
cpus = sys.argv[4]
json_out = pathlib.Path(sys.argv[5])

def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()

exe_sha = sha256(oracle_bin)
primary_cases = [
    'm5_st6_full', 'm5_st6_drag_ext', 'm5_st6_wcap_ext2',
    'm5_st6_surf_asym', 'm5_st6_sbot_ripples', 'm5_st6_triad_lta11',
]
matched_primary = 0
total_primary_files = 0
for cname in primary_cases:
    cdir = root / 'tests/cases' / cname
    m = swg_evidence.load_strict(cdir / 'case.json')
    rdir = oracle_dir / cname
    rdir.mkdir(parents=True, exist_ok=True)
    deck = cdir / m['deck']
    assert sha256(deck) == m['deck_sha256'], f'{cname}: deck sha mismatch'
    (rdir / 'INPUT').write_bytes(deck.read_bytes())
    for ent in m['inputs']:
        ip = root / ent['src']
        assert sha256(ip) == ent['sha256'], f'{cname}: input {ent["name"]} sha mismatch'
        (rdir / ent['name']).write_bytes(ip.read_bytes())
    res = subprocess.run(['timeout', '120', 'nice', '-n', '19', 'taskset', '-c', cpus, oracle_bin],
                         cwd=rdir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    ptxt = (rdir / 'PRINT').read_text(errors='replace') if (rdir / 'PRINT').exists() else ''
    assert res.returncode == 0 and (rdir / 'norm_end').exists() and '** Error' not in ptxt and 'Severe error' not in ptxt, \
        f'{cname}: oracle run failed'
    for fname, want_sha in sorted(m['reference']['outputs'].items()):
        got_sha = sha256(rdir / fname)
        assert got_sha == want_sha, f'{cname}/{fname}: sha256 mismatch ({got_sha} != {want_sha})'
        total_primary_files += 1
    matched_primary += 1
    print(f'  [PASS] case.json {cname}: {len(m["reference"]["outputs"])}/{len(m["reference"]["outputs"])} output sha256 MATCH (exe={exe_sha[:8]})')

vref = swg_evidence.load_strict(root / 'tests/m5_st6/variants_ref.json')
matched_variants = 0
total_variant_files = 0
for v in vref['variants']:
    cname = v['case']
    cdir = root / 'tests/cases' / cname
    vpath = cdir / v['deck']
    assert sha256(vpath) == v['deck_sha256'], f'{cname}/{v["deck"]}: deck sha mismatch'
    rdir = oracle_dir / f'{cname}__{vpath.stem}'
    rdir.mkdir(parents=True, exist_ok=True)
    (rdir / 'INPUT').write_bytes(vpath.read_bytes())
    for fn in v['inputs']:
        (rdir / fn).write_bytes((cdir / fn).read_bytes())
    res = subprocess.run(['timeout', '120', 'nice', '-n', '19', 'taskset', '-c', cpus, oracle_bin],
                         cwd=rdir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    ptxt = (rdir / 'PRINT').read_text(errors='replace') if (rdir / 'PRINT').exists() else ''
    assert res.returncode == 0 and (rdir / 'norm_end').exists() and '** Error' not in ptxt and 'Severe error' not in ptxt, \
        f'{cname}/{v["deck"]}: variant run failed'
    for fname, want_sha in sorted(v['outputs'].items()):
        got_sha = sha256(rdir / fname)
        assert got_sha == want_sha, f'{cname}/{v["deck"]}/{fname}: sha256 mismatch'
        total_variant_files += 1
    matched_variants += 1
    print(f'  [PASS] variant {cname}/{v["deck"]}: {len(v["outputs"])}/{len(v["outputs"])} output sha256 MATCH')

summary = {
    'lane': 'm5-src-ext-st6',
    'exe_sha256': exe_sha,
    'primary_cases_matched': matched_primary,
    'primary_output_hashes_matched': total_primary_files,
    'variants_matched': matched_variants,
    'variant_output_hashes_matched': total_variant_files,
    'verdict': 'PASS',
}
json_out.write_text(json.dumps(summary, indent=2) + '\n')
print(f'ORACLE SHA-256 SUMMARY: {matched_primary}/6 primary ({total_primary_files} files) + {matched_variants}/9 variants ({total_variant_files} files) MATCH!')
PY

echo "=== [${LANE}] Step 9: Clean scratch & check lane disk footprint ==="
rm -rf "${BUILD_DIR}" "${ORACLE_DIR}"
du -sh "${OUT_DIR}"
"${ROOT}/scripts/agent/disk_check.sh" || echo "[NOTE] disk_check.sh returned non-zero (check if external sibling/critic worktrees triggered global check)"

echo "=== [${LANE}] GATE PASS ==="
