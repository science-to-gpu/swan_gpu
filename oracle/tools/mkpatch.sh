#!/usr/bin/env bash
# Regenerate oracle/patches/*.patch (and the parity mutant patch) from oracle/tools/instrument.py and the
# runtime sources.  The pristine tree is only read.  Deterministic output (no timestamps in the patches).
set -euo pipefail
export LC_ALL=C
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
source "$ROOT/scripts/host.sh"
PY="${SWG_PY:-python3}"
SRC="$ROOT/external/swan4151/swan4151"
# scratch: three copies of the source tree below the lane's data directory (anchored paths with literal names)
mkdir -p "${SWG_DATA:?}/m0-oracle/mkpatch"
cd "${SWG_DATA:?}/m0-oracle/mkpatch"
rm -rf -- "${SWG_DATA:?}/m0-oracle/mkpatch/a" "${SWG_DATA:?}/m0-oracle/mkpatch/b" "${SWG_DATA:?}/m0-oracle/mkpatch/c" \
  "${SWG_DATA:?}/m0-oracle/mkpatch/d" "${SWG_DATA:?}/m0-oracle/mkpatch/q2" "${SWG_DATA:?}/m0-oracle/mkpatch/q3"
cp -r "$SRC" a; cp -r "$SRC" b
"$PY" "$ROOT/oracle/tools/instrument.py" b
cp -r "$SRC" c
"$PY" "$ROOT/oracle/tools/instrument.py" c --mutant
cp -r "$SRC" d
"$PY" "$ROOT/oracle/tools/instrument.py" d --mutant-src
cp -r "$SRC" q2; "$PY" "$ROOT/oracle/tools/instrument.py" q2 --canary q2
cp -r "$SRC" q3; "$PY" "$ROOT/oracle/tools/instrument.py" q3 --canary q3
d() { diff -u --label "a/$1" --label "b/$1" "$2/$1" "$3/$1" || true; }
dn() { diff -u --label /dev/null --label "b/$1" /dev/null "b/$1" || true; }
mkdir -p "$ROOT/oracle/patches" "$ROOT/oracle/tools/mutant"
{ d Makefile a b; dn swgsp.ftn90; dn swgaud.ftn90; } > "$ROOT/oracle/patches/0001-swgsp-runtime.patch"
{ for f in swancom1.ftn SwanCompUnstruc.ftn90 SwanConvStopc.ftn90 SwanConvAccur.ftn90; do d "$f" a b; done; } \
  > "$ROOT/oracle/patches/0002-savepoints.patch"
d swancom1.ftn b c > "$ROOT/oracle/tools/mutant/bad-savepoint.patch"
d swancom1.ftn b d > "$ROOT/oracle/tools/mutant/bad-source.patch"
d swancom1.ftn a q2 > "$ROOT/oracle/tools/canary/q2-actot-poison.patch"
d swancom1.ftn a q3 > "$ROOT/oracle/tools/canary/q3-cad-poison.patch"
rm -rf -- "${SWG_DATA:?}/m0-oracle/mkpatch/a" "${SWG_DATA:?}/m0-oracle/mkpatch/b" "${SWG_DATA:?}/m0-oracle/mkpatch/c" \
  "${SWG_DATA:?}/m0-oracle/mkpatch/d" "${SWG_DATA:?}/m0-oracle/mkpatch/q2" "${SWG_DATA:?}/m0-oracle/mkpatch/q3"
wc -l "$ROOT"/oracle/patches/*.patch "$ROOT"/oracle/tools/mutant/*.patch "$ROOT"/oracle/tools/canary/q[23]-*.patch
sha256sum "$ROOT"/oracle/patches/*.patch
