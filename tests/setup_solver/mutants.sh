#!/usr/bin/env bash
# Live mutant suite for lane/stage2-setup-surfbeat (M-S2E + #44 D-M4-SCOPE).
# Mutates ONLY a scratch copy of src/phys/setup_solver/ (never touches the working tree), compiles cleanly with
# -Werror, runs against the verbatim compiled SWAN 41.51 .o reference records, and proves:
#   - unmutated control PASSES (rc == 0, failures 0)
#   - every single physics/sign/BC/stencil/order mutant is KILLED (rc == 1, failures > 0)
# Usage: bash tests/setup_solver/mutants.sh <repo_root> <scratch_dir> <ref_records>
set -euo pipefail
export LC_ALL=C

ROOT="$1"
SCRATCH="$2"
REF="$3"
T="$ROOT/tests/setup_solver"
RUN=(nice -n 19 taskset -c "${SWG_CPUS:-5,11}")
CXX_STRICT=(-std=c++17 -O2 "-I$SCRATCH/mut_inc" "-I$ROOT/src" "-I$T"
            -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion
            -Werror -ffp-contract=off -fno-fast-math)

MUT_INC="$SCRATCH/mut_inc"
MUT_DIR="$MUT_INC/phys/setup_solver"
rm -rf "$MUT_INC"
mkdir -p "$MUT_DIR"
trap 'rm -rf "$MUT_INC" "$SCRATCH/t_mut"' EXIT

reset_copy() {
  cp "$ROOT"/src/phys/setup_solver/*.h "$MUT_DIR/"
}

# Unmutated control: must compile and exit 0 with 0 failures
reset_copy
"${RUN[@]}" g++ "${CXX_STRICT[@]}" "$T/test_setup_solver.cpp" -o "$SCRATCH/t_mut" -lm
ctrl_out="$(timeout 300 "${RUN[@]}" "$SCRATCH/t_mut" --ref "$REF")"
if ! echo "$ctrl_out" | grep -q "cases 53/53 (52 verbatim + 1 swompu), words compared [1-9][0-9]*, failures 0$"; then
  echo "[mutants] FAIL: unmutated control failed!" >&2
  echo "$ctrl_out" | tail -20 >&2
  exit 1
fi
echo "[mutants] CONTROL PASS ($(echo "$ctrl_out" | tail -1))"

killed=0
total=0

run_mutant() {
  local name="$1" file="$2" old="$3" new="$4" prefix="$5"
  total=$((total + 1))
  reset_copy
  local target="$MUT_DIR/$file"
  python3 - "$target" "$old" "$new" <<'PY'
import sys
p, old, new = sys.argv[1:4]
txt = open(p).read()
if old not in txt:
    sys.exit(f"[mutants] pattern not found in {p}: {old!r}")
out = txt.replace(old, new, 1)
if out == txt:
    sys.exit(f"[mutants] no-op replacement in {p}")
open(p, "w").write(out)
PY
  if cmp -s "$ROOT/src/phys/setup_solver/$file" "$target"; then
    echo "[mutants] FAIL $name: file unchanged" >&2
    exit 1
  fi
  "${RUN[@]}" g++ "${CXX_STRICT[@]}" "$T/test_setup_solver.cpp" -o "$SCRATCH/t_mut" -lm
  local rc=0
  local out=""
  set +e
  out="$(timeout 300 "${RUN[@]}" "$SCRATCH/t_mut" --ref "$REF" --only "$prefix" 2>&1)"
  rc=$?
  set -e
  local summary
  summary="$(echo "$out" | grep '^\[setup_solver\]' | tail -1)"
  if [[ "$rc" -ne 1 ]] || ! echo "$summary" | grep -Eq 'failures [1-9][0-9]*$'; then
    echo "[mutants] SURVIVED $name (rc=$rc): $summary" >&2
    echo "$out" | tail -20 >&2
    exit 1
  fi
  killed=$((killed + 1))
  echo "[mutants] KILLED $name ($file, --only $prefix): $summary"
}

run_mutant "M01_setup2d_rhs_sign"       "setup2d.h"             \
  "const real sx = wfrcx[i0] + wfrcx[indxr - 1], sy = wfrcy[i0] + wfrcy[indxr - 1];" \
  "const real sx = wfrcx[i0] - wfrcx[indxr - 1], sy = wfrcy[i0] + wfrcy[indxr - 1];" \
  "su_small"

run_mutant "M02_setup2d_dirichlet_bc"   "setup2d.h"             \
  "rhs[indx - 1] = wet(depth, indx, c.depmin) ? setup[indx - 1] : real(0.0f);" \
  "rhs[indx - 1] = wet(depth, indx, c.depmin) ? real(0.0f) : setup[indx - 1];" \
  "su_lsetup2"

run_mutant "M03_setupp_supcor_shift"    "setup2d.h"             \
  "const real s_upcor = s_updp - c.psetup2;" \
  "const real s_upcor = s_updp + c.psetup2;" \
  "su_mid"

run_mutant "M04_chgbas_periodic_twice"  "surfbeat.h"            \
  "if (x1b > x2hi && x1b - period > x2lo) twice = true;" \
  "if (x1b > x2hi && x1b - period > x2lo) twice = false;" \
  "cb_per"

run_mutant "M05_iem_srfbeat_biphase"    "surfbeat.h"            \
  "const real t1 = (real(-0.5f) * kblx_row[ix]) * mu;" \
  "const real t1 = (real(0.5f) * kblx_row[ix]) * mu;" \
  "sb_unif"

run_mutant "M06_iem_initig_log_freq"    "surfbeat.h"            \
  "ev = chgbas_point(freq_mod, spcsig_ig, real(0.0f), spec1_tmp, spec2_tmp, ntf, msc_ig);" \
  "(void)freq_mod; ev = chgbas_point(freqs_unif, spcsig_ig, real(0.0f), spec1_tmp, spec2_tmp, ntf, msc_ig);" \
  "sb_log"

run_mutant "M07_find_obst_fmarker"      "obst_ext.h"            \
  "if (fmarker_val == 1 || numobs <= 0 || obsts == nullptr) return 0;" \
  "if (fmarker_val == 99 || numobs <= 0 || obsts == nullptr) return 0;" \
  "ob_unstr"

run_mutant "M08_swompu_bsbt_link10"     "obst_ext.h"            \
  "chk(1, 2); chk(2, 1); chk(1, 6); chk(2, 2); chk(1, 10);" \
  "chk(1, 2); chk(2, 1); chk(1, 6); chk(2, 2); chk(1, 9);" \
  "swompu_bsbt"

run_mutant "M09_spredt_curv_sph"        "obst_ext.h"            \
  "idx = idx / (clat * c.lendeg);" \
  "(void)clat; idx = idx / c.lendeg;" \
  "sp_curv_sph"

run_mutant "M10_diffpar_eikonal"        "unstruct_diff_force.h" \
  "difparam_out = sqrt_r(real(1.0f) + delta);" \
  "difparam_out = sqrt_r(real(1.0f) + real(0.5f) * delta);" \
  "ud_cart"

run_mutant "M11_force_dual_sign"        "unstruct_diff_force.h" \
  "dsxydy = (-dsxydy) / area_f;" \
  "dsxydy = dsxydy / area_f;" \
  "ud_cart"

run_mutant "M12_intgrat_finite_ctail"   "unstruct_diff_force.h" \
  "const real ctail = (fmax > real(100.0f))" \
  "const real ctail = (fmax > real(1.0f))" \
  "ig_t1_fin"

echo "[mutants] KILLED ${killed}/${total}"
if [[ "$killed" -ne "$total" || "$total" -eq 0 ]]; then
  exit 1
fi
