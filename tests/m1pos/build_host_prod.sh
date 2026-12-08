#!/usr/bin/env bash
# Build the PROD validation hosted SWAN binary (lane m1b-m1pos-integrate, critic A1 fix).
# Usage: build_host_prod.sh <repo-root> <out-dir> <path/to/val/libswg_host_prod.so>
# 1. host/build_host.sh compiles the patched SWAN copy (its link step uses -lswg_host = the STRICT DSO);
# 2. the compiled objects are relinked with -lswg_host_prod (asserting 0 Fortran recompiles);
# 3. fail closed unless DT_NEEDED names libswg_host_prod.so (and not libswg_host.so) and ldd resolves
#    exactly <lib>; the fingerprint records the hash of the DSO ldd resolves.
set -euo pipefail
ROOT="$(readlink -f "$1")"; OUT="$(readlink -m "$2")"; LIB="$(readlink -f "$3")"
[[ "$(basename "$LIB")" == "libswg_host_prod.so" ]] || { echo "build_host_prod: expected libswg_host_prod.so, got $LIB" >&2; exit 2; }
"$ROOT/host/build_host.sh" "$ROOT" "$OUT" "$LIB"
source "$ROOT/scripts/host.sh"
LIBDIR="$(dirname "$LIB")"
cd "$OUT/src"
rm -f -- swangpu "$OUT/swangpu"
LOG="$OUT/relink_prod.log"
nice -n 19 make ser FLAGS_OPT="-O" SWAN_EXE=swangpu \
  LIBS_SER="-L$LIBDIR -lswg_host_prod -Wl,-rpath,$LIBDIR -Wl,--allow-shlib-undefined" > "$LOG" 2>&1 \
  || { tail -30 "$LOG" >&2; exit 1; }
rec="$(grep -cE '^gfortran .* -c ' "$LOG" || true)"
[[ "$rec" == 0 ]] || { echo "build_host_prod: expected 0 recompiles on relink, saw $rec" >&2; exit 1; }
[[ -x swangpu ]] || { echo "build_host_prod: no swangpu after relink" >&2; exit 1; }
needed="$(readelf -d swangpu | sed -n 's/.*Shared library: \[\(libswg_host[^]]*\)\].*/\1/p')"
[[ "$needed" == "libswg_host_prod.so" ]] || { echo "build_host_prod: DT_NEEDED libswg_host* = '$needed'" >&2; exit 1; }
resolved="$(ldd swangpu | sed -n 's/^[[:space:]]*libswg_host_prod\.so => \([^ ]*\) .*/\1/p')"
[[ -n "$resolved" && "$(readlink -f "$resolved")" == "$LIB" ]] || { echo "build_host_prod: ldd resolves '$resolved', want $LIB" >&2; exit 1; }
cp swangpu "$OUT/swangpu"
FP="$OUT/swangpu.fingerprint"
grep -vE '^(exe_sha256|libswg_host_sha256|linked_lib|resolved_lib):' "$FP" > "$FP.tmp" || true
{ cat "$FP.tmp"
  echo "linked_lib: libswg_host_prod.so"
  echo "resolved_lib: $LIB"
  echo "libswg_host_sha256: $(sha256sum "$LIB" | cut -d' ' -f1)"
  echo "exe_sha256: $(sha256sum "$OUT/swangpu" | cut -d' ' -f1)"; } > "$FP"
rm -f -- "$FP.tmp"
