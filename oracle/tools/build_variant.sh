#!/usr/bin/env bash
# Build the lane's extra oracle variants (all from a fresh copy of the pristine source + oracle/patches)
# and attest them like scripts/build_oracle.sh does.  The reference variants serial/ref0/ref64/inst/cov are
# built by scripts/build_oracle.sh (manager-owned); this script only adds:
#   inst0   = ref0 flags  + savepoint patches   (state twin of ref0)
#   inst64  = ref64 flags + savepoint patches   (state twin of ref64)
#   o0      = pristine source, `-O0 -g`         (unoptimised twin that runs: ref0's -fcheck=all aborts SWAN at input)
#   o0i     = o0 flags + savepoint patches      (state twin of o0)
#   fma     = pristine source, `-O2 -mfma -ffp-contract=fast` (REAL*4 twin with fused multiply-add, as GPUs contract)
#   fmai    = fma flags + savepoint patches     (state twin of fma)
#   chk0    = pristine source, ref0 flags without the pointer check (diagnostic: where does SWAN trip a run-time check)
#   q1one / q1zero = pristine source + oracle/tools/canary/q1-qb-{one,zero}.patch, serial flags: canaries for oracle
#             quirk Q1 (KTETA unassigned when ISURF = 0); they DEFINE the value so that QB becomes 1 resp. 0
#   q2poison / q3poison = pristine source + oracle/tools/canary/q2-actot-poison.patch / q3-cad-poison.patch, serial
#             flags: poisoning canaries of quirks Q2 (stale M_WCAP moments) and Q3 (CAS/CAD outside SPROSD's writes),
#             decision L0021; an admitted deck must give outputs byte-identical to serial (lane m1b-fixtures)
#   mutant  = inst + oracle/tools/mutant/bad-savepoint.patch  (parity-gate mutant; must FAIL parity)
#   mutsrc  = inst + oracle/tools/mutant/bad-source.patch     (sub-source mutant, bottom friction; must FAIL parity)
#   audit   = inst + `-g -fsanitize=thread -fno-tree-pta` hooks linked against oracle/tools/swg_audit_rt.c (no libtsan)
# Usage: oracle/tools/build_variant.sh <inst0|inst64|o0|o0i|fma|fmai|chk0|q1one|q1zero|q2poison|q3poison|mutant|mutsrc|audit>
set -euo pipefail
export LC_ALL=C
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
V="${1:?variant}"
source "$ROOT/scripts/host.sh"   # compilers (gfortran, gcc) from the toolchain $SWG_ENV; FC stays unset for platform.pl
SRC="$ROOT/external/swan4151/swan4151"
EXTRA=""
PRISTINE=0
case "$V" in
  o0)     OPT="-O0 -g"; PRISTINE=1 ;;
  o0i)    OPT="-O0 -g" ;;
  fma)    OPT="-O2 -mfma -ffp-contract=fast"; PRISTINE=1 ;;
  fmai)   OPT="-O2 -mfma -ffp-contract=fast" ;;
  chk0)   OPT="-O0 -g -fcheck=all,no-pointer -ffpe-trap=invalid,zero"; PRISTINE=1 ;;
  q1one)  OPT="-O"; PRISTINE=1; EXTRA="$ROOT/oracle/tools/canary/q1-qb-one.patch" ;;
  q1zero) OPT="-O"; PRISTINE=1; EXTRA="$ROOT/oracle/tools/canary/q1-qb-zero.patch" ;;
  q2poison) OPT="-O"; PRISTINE=1; EXTRA="$ROOT/oracle/tools/canary/q2-actot-poison.patch" ;;
  q3poison) OPT="-O"; PRISTINE=1; EXTRA="$ROOT/oracle/tools/canary/q3-cad-poison.patch" ;;
  mutsrc) OPT="-O"; EXTRA="$ROOT/oracle/tools/mutant/bad-source.patch" ;;
  inst0)  OPT="-O0 -g -fcheck=all -ffpe-trap=invalid,zero" ;;
  inst64) OPT="-O -fdefault-real-8 -fdefault-double-8" ;;
  mutant) OPT="-O"; EXTRA="$ROOT/oracle/tools/mutant/bad-savepoint.patch" ;;
  # -fno-tree-pta: without points-to analysis the compiler also hooks accesses to a routine's OWN address-taken
  # locals (otherwise Fortran's no-escape rule hides them and only accesses through dummy arguments are seen)
  audit)  OPT="-O -g -fsanitize=thread --param tsan-instrument-func-entry-exit=0 -fno-tree-pta" ;;
  *) echo "unknown variant $V" >&2; exit 2 ;;
esac
B="$ROOT/oracle/build/$V"
case "$V" in   # literal paths only (never rm -rf a variable path)
  inst0)  rm -rf -- "$ROOT/oracle/build/inst0" ;;
  inst64) rm -rf -- "$ROOT/oracle/build/inst64" ;;
  mutant) rm -rf -- "$ROOT/oracle/build/mutant" ;;
  audit)  rm -rf -- "$ROOT/oracle/build/audit" ;;
  o0)     rm -rf -- "$ROOT/oracle/build/o0" ;;
  o0i)    rm -rf -- "$ROOT/oracle/build/o0i" ;;
  fma)    rm -rf -- "$ROOT/oracle/build/fma" ;;
  fmai)   rm -rf -- "$ROOT/oracle/build/fmai" ;;
  chk0)   rm -rf -- "$ROOT/oracle/build/chk0" ;;
  q1one)  rm -rf -- "$ROOT/oracle/build/q1one" ;;
  q1zero) rm -rf -- "$ROOT/oracle/build/q1zero" ;;
  q2poison) rm -rf -- "$ROOT/oracle/build/q2poison" ;;
  q3poison) rm -rf -- "$ROOT/oracle/build/q3poison" ;;
  mutsrc) rm -rf -- "$ROOT/oracle/build/mutsrc" ;;
esac
mkdir -p "$ROOT/oracle/build"; cp -r "$SRC" "$B"; cd "$B"
perl platform.pl >/dev/null
n=0
if [[ "$PRISTINE" == 0 ]]; then
  for p in "$ROOT"/oracle/patches/*.patch $EXTRA; do patch -p1 < "$p" >/dev/null; n=$((n+1)); done
  [[ "$n" -ge 2 ]] || { echo "$V: patches missing" >&2; exit 1; }
else
  for p in $EXTRA; do patch -p1 < "$p" >/dev/null; done
fi
LOG="$ROOT/oracle/build/$V.build.log"
if [[ "$V" == audit ]]; then
  # compile everything with the access hooks; the link of `make` would pull libtsan, so link by hand below
  nice -n 19 make ser FLAGS_OPT="$OPT" > "$LOG" 2>&1 || true
  objs="$(make -pn ser FLAGS_OPT="$OPT" 2>/dev/null | sed -n 's/^SWAN_OBJS = //p' | head -1)"
  objs="$(echo "$objs" | sed 's/\$(EXTO)/o/g; s/\$(PART_OBJS)//; s/\$(NCF_OBJS)//')"
  for o in $objs; do [[ -f "$o" ]] || { echo "audit: object $o missing" >&2; tail -20 "$LOG" >&2; exit 1; }; done
  # the savepoint runtime itself must not be traced: recompile it without the hooks (with a frame pointer and
  # without sibling calls, so that the audit runtime can find the solver's stack pointer through SWGTKB)
  RTF="-O -g -fno-omit-frame-pointer -fno-optimize-sibling-calls -w -fno-second-underscore -fallow-argument-mismatch -ffree-line-length-none"
  echo "gfortran swgsp.f90 -c $RTF  # audit: runtime without hooks" >> "$LOG"
  # shellcheck disable=SC2086
  gfortran swgsp.f90 -c $RTF
  CRT="-O2 -g -fno-omit-frame-pointer -fno-builtin -fno-tree-loop-distribute-patterns -Wall -Werror"
  echo "gcc $CRT -c swg_audit_rt.c  # audit runtime" >> "$LOG"
  # shellcheck disable=SC2086
  gcc $CRT -c "$ROOT/oracle/tools/swg_audit_rt.c" -o swg_audit_rt.o
  objs="$(echo "$objs" | sed 's/swgaud\.o/swg_audit_rt.o/')"
  rm -f swan.exe
  # shellcheck disable=SC2086
  gfortran $objs -O -g -o swan.exe
  # (no `grep -q` on a pipe: with pipefail the early exit of grep kills nm and fails the check)
  nm swan.exe > swan.nm; ldd swan.exe > swan.ldd; nm swancom1.o > swancom1.nm; nm swgsp.o > swgsp.nm
  grep -c ' T __tsan_read4' swan.nm >/dev/null || { echo "audit: hooks not linked" >&2; exit 1; }
  if grep -c tsan swan.ldd >/dev/null; then echo "audit: libtsan linked" >&2; exit 1; fi
  grep -c ' U __tsan_' swancom1.nm >/dev/null || { echo "audit: swancom1.o has no hooks" >&2; exit 1; }
  if grep -c ' U __tsan_' swgsp.nm >/dev/null; then echo "audit: runtime is hooked" >&2; exit 1; fi
else
  nice -n 19 make ser FLAGS_OPT="$OPT" > "$LOG" 2>&1 || { tail -20 "$LOG" >&2; exit 1; }
fi
[[ -x swan.exe ]] || { echo "no swan.exe" >&2; exit 1; }
want="$(echo "$OPT" | tr -s ' ')"
bad="$(grep -E '^gfortran .* -c ' "$LOG" | grep -v 'audit: runtime without hooks' | grep -vcF -- "$want " || true)"
[[ "$bad" == 0 ]] || { echo "attestation failed: $bad compile lines without '$want'" >&2; exit 1; }
{ echo "variant: $V"; echo "flags: $OPT"; echo "compiler: $(gfortran --version | head -1)";
  echo "tarball_sha256: $(grep swan4151.tar.gz "$ROOT/oracle/SHA256SUMS" | cut -d' ' -f1)";
  if [[ "$PRISTINE" == 0 ]]; then echo "patches_sha256: $(cat "$ROOT"/oracle/patches/*.patch $EXTRA | sha256sum | cut -d' ' -f1)"; elif [[ -n "$EXTRA" ]]; then echo "patches_sha256: $(cat $EXTRA | sha256sum | cut -d' ' -f1) (canary on pristine source)"; else echo "patches_sha256: none (pristine source)"; fi;
  [[ "$V" == audit ]] && echo "audit_rt_sha256: $(sha256sum "$ROOT/oracle/tools/swg_audit_rt.c" | cut -d' ' -f1)";
  echo "compile_lines: $(grep -cE '^gfortran .* -c ' "$LOG")"; echo "exe_sha256: $(sha256sum swan.exe | cut -d' ' -f1)"; } > "$ROOT/oracle/build/$V.fingerprint"
cat "$ROOT/oracle/build/$V.fingerprint"
