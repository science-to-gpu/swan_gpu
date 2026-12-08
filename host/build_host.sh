#!/usr/bin/env bash
# Build the hosted SWAN binary `swangpu`: fresh copy of the pristine SWAN 41.51 source
# + host/patches/*.patch + host/src/*.f90, compiled by SWAN's own Makefile with the oracle's flags
# (the oracle's gfortran from scripts/host.sh, FLAGS_OPT=-O) and linked against libswg_host.so.
# Usage: build_host.sh [--lib swg_host|swg_host_prod] <repo-root> <out-dir> <path/to/lib<name>.so>
#   --lib names the DSO the executable links (-l<name>, DT_NEEDED lib<name>.so). Without --lib the name is taken
#   from the library path (libswg_host.so -> swg_host, libswg_host_prod.so -> swg_host_prod; default swg_host).
#   An unknown name, a path whose file name is not lib<name>.so, or a missing file fails closed (INBOX
#   2026-12-07T03:45Z A1: a prod DSO path used to be linked as -lswg_host = the STRICT DSO of the same directory).
# Never edits external/ (the copy is patched). Attests that every compile line carries the flags.
set -euo pipefail
LIBNAME=""
if [[ "${1:-}" == "--lib" ]]; then
  [[ $# -ge 2 ]] || { echo "build_host: --lib needs a name (swg_host|swg_host_prod)" >&2; exit 2; }
  LIBNAME="$2"; shift 2
  case "$LIBNAME" in swg_host|swg_host_prod) ;; *) echo "build_host: unknown --lib '$LIBNAME' (swg_host|swg_host_prod)" >&2; exit 2 ;; esac
fi
[[ $# -eq 3 ]] || { echo "usage: build_host.sh [--lib swg_host|swg_host_prod] <repo-root> <out-dir> <path/to/lib<name>.so>" >&2; exit 2; }
ROOT="$(readlink -f "$1")"; OUT="$2"; LIB="$(readlink -m "$3")"
[[ -f "$LIB" ]] || { echo "build_host: missing library $3" >&2; exit 1; }
LIBFILE="$(basename "$LIB")"
if [[ -z "$LIBNAME" ]]; then
  case "$LIBFILE" in libswg_host.so) LIBNAME=swg_host ;; libswg_host_prod.so) LIBNAME=swg_host_prod ;;
    *) echo "build_host: cannot infer --lib from '$LIBFILE' (pass --lib swg_host|swg_host_prod)" >&2; exit 2 ;; esac
fi
[[ "$LIBFILE" == "lib$LIBNAME.so" ]] || { echo "build_host: --lib $LIBNAME but the library file is $LIBFILE" >&2; exit 2; }
OPT="-O"
source "$ROOT/scripts/host.sh"   # compilers from SWG_ENV
SRC="$ROOT/external/swan4151/swan4151"
[[ -d "$SRC" ]] || { echo "missing $SRC (run scripts/fetch_swan.sh)" >&2; exit 1; }
OUT="$(readlink -m "$OUT")"
case "$OUT" in */build/*/host) ;; *) echo "refusing to build into '$OUT'" >&2; exit 2 ;; esac
mkdir -p "$OUT"
B="$OUT/src"
rm -rf -- "$OUT/src"
cp -r "$SRC" "$B"
cd "$B"
n=0
for p in "$ROOT"/host/patches/*.patch; do
  [[ -f "$p" ]] || continue
  patch -p1 --no-backup-if-mismatch < "$p" > /dev/null
  n=$((n + 1))
done
[[ "$n" -gt 0 ]] || { echo "no patches in host/patches" >&2; exit 1; }
cp "$ROOT"/host/src/*.f90 .
perl platform.pl > /dev/null
LOG="$OUT/build.log"
LIBDIR="$(dirname "$LIB")"
# make overrides (not macros.inc edits: `make config` re-runs platform.pl). The shared library was
# linked by the system toolchain; its own dependencies are resolved at run time, not by conda's ld.
nice -n 19 make ser FLAGS_OPT="$OPT" SWAN_EXE=swangpu \
  LIBS_SER="-L$LIBDIR -l$LIBNAME -Wl,-rpath,$LIBDIR -Wl,--allow-shlib-undefined" > "$LOG" 2>&1 \
  || { tail -30 "$LOG" >&2; exit 1; }
[[ -x swangpu ]] || { echo "no swangpu" >&2; exit 1; }
needed="$(readelf -d swangpu | sed -n 's/.*Shared library: \[\(libswg_host[^]]*\)\].*/\1/p')"
[[ "$needed" == "lib$LIBNAME.so" ]] || { echo "build_host: DT_NEEDED libswg_host* = '$needed', want lib$LIBNAME.so" >&2; exit 1; }
want="$(echo "$OPT" | tr -s ' ')"
bad="$(grep -E '^gfortran .* -c ' "$LOG" | grep -vcF -- "$want " || true)"
[[ "$bad" == 0 ]] || { echo "attestation failed: $bad compile lines without '$want'" >&2; exit 1; }
cp swangpu "$OUT/swangpu"
{ echo "variant: swangpu"; echo "flags: $OPT"; echo "compiler: $(gfortran --version | head -1)"
  echo "tarball_sha256: $(grep swan4151.tar.gz "$ROOT/oracle/SHA256SUMS" | cut -d' ' -f1)"
  echo "host_patches_sha256: $(cat "$ROOT"/host/patches/*.patch "$ROOT"/host/src/*.f90 | sha256sum | cut -d' ' -f1)"
  echo "compile_lines: $(grep -cE '^gfortran .* -c ' "$LOG")"
  echo "linked_lib: lib$LIBNAME.so"
  echo "libswg_host_sha256: $(sha256sum "$LIB" | cut -d' ' -f1)"
  echo "exe_sha256: $(sha256sum "$OUT/swangpu" | cut -d' ' -f1)"; } > "$OUT/swangpu.fingerprint"
