#!/usr/bin/env bash
# Self-check of a SWAN_GPU container install tree (docker/Dockerfile runs it in the builder and the runtime stage).
# Usage: verify_install.sh <prefix> [--no-ldd]
# Fails closed unless: every shipped binary exists; every ELF has a RUNPATH made of $ORIGIN entries only (no build path,
# no toolkit path); release swangpu resolves lib/libswg_host.so and validation swangpu resolves val/lib/libswg_host.so
# (two distinct DSOs); every dependency resolves (libcuda.so.1 excepted: the NVIDIA driver library is provided by the
# container runtime when the container starts with GPU access); BUILD_INFO.json parses; the Python tools import.
set -euo pipefail
export LC_ALL=C
P="${1:?usage: verify_install.sh <prefix> [--no-ldd]}"
LDD=1
[[ "${2:-}" == --no-ldd ]] && LDD=0
die() { echo "[verify_install] FAIL: $*" >&2; exit 1; }
for f in bin/swangpu bin/swg-serve bin/swg-replay lib/libswg_host.so val/bin/swangpu val/bin/swg-serve val/lib/libswg_host.so \
         tools/swg-batch BUILD_INFO.json share/doc/LICENSE share/doc/NOTICE share/doc/SHA256SUMS; do
  [[ -f "$P/$f" ]] || die "missing $P/$f"
done
for e in bin/swangpu bin/swg-serve bin/swg-replay val/bin/swangpu val/bin/swg-serve; do [[ -x "$P/$e" ]] || die "$e not executable"; done
want_runpath() {  # want_runpath <elf> <exact RUNPATH>
  local rp
  rp="$(readelf -d "$1" | sed -n 's/.*(\(RUNPATH\|RPATH\)).*\[\(.*\)\]/\1=\2/p')"
  [[ "$rp" == "RUNPATH=$2" ]] || die "$1: dynamic search path '$rp', want RUNPATH=$2"
}
for e in bin/swangpu bin/swg-serve bin/swg-replay val/bin/swangpu val/bin/swg-serve; do want_runpath "$P/$e" '$ORIGIN/../lib'; done
for l in lib/libswg_host.so val/lib/libswg_host.so; do want_runpath "$P/$l" '$ORIGIN'; done
for e in bin/swangpu val/bin/swangpu; do
  readelf -d "$P/$e" | grep -q 'Shared library: \[libswg_host.so\]' || die "$e does not link libswg_host.so"
done
[[ "$(sha256sum < "$P/lib/libswg_host.so")" != "$(sha256sum < "$P/val/lib/libswg_host.so")" ]] \
  || die "release and validation libswg_host.so are identical (expected two builds)"
if grep -rqsE '/opt/swan_gpu/(build|src)|/home/' <(for f in "$P"/bin/* "$P"/val/bin/* "$P"/lib/* "$P"/val/lib/*; do
     [[ -L "$f" ]] || readelf -d "$f" 2> /dev/null; done); then
  die "an installed ELF carries a build-machine path in its dynamic section"
fi
if [[ "$LDD" == 1 ]]; then
  for e in bin/swangpu bin/swg-serve bin/swg-replay val/bin/swangpu val/bin/swg-serve; do
    miss="$(ldd "$P/$e" | awk '/not found/ && $1 != "libcuda.so.1" {print $1}')"
    [[ -z "$miss" ]] || die "$e: unresolved libraries: $miss"
  done
  for pair in "bin/swangpu:lib" "val/bin/swangpu:val/lib"; do   # ldd prints $ORIGIN/../lib unnormalised: compare realpaths
    e="${pair%%:*}" l="${pair##*:}"
    got="$(ldd "$P/$e" | awk '$1 == "libswg_host.so" {print $3}')"
    [[ -n "$got" && "$(readlink -f "$got")" == "$(readlink -f "$P/$l/libswg_host.so")" ]] \
      || die "$e resolves libswg_host.so to '$got', not $l/libswg_host.so"
  done
fi
PYTHONDONTWRITEBYTECODE=1 python3 -I -B -c 'import importlib.util as u, sys; s = u.spec_from_file_location("strictjson", sys.argv[2])
m = u.module_from_spec(s); s.loader.exec_module(m); d = m.load_strict(sys.argv[1]); assert d["schema"] == "swan_gpu-container-build/1", d' \
  "$P/BUILD_INFO.json" "$P/tools/swgcmp/strictjson.py" || die "BUILD_INFO.json"
PYTHONDONTWRITEBYTECODE=1 python3 -I -B "$P/tools/swg-batch" --help > /dev/null || die "tools/swg-batch does not start"
PYTHONDONTWRITEBYTECODE=1 python3 -I -B -c 'import sys; sys.path.insert(0, sys.argv[1]); import swg_batch, swg_viz, swgcmp, swgio' \
  "$P/tools" || die "Python tools do not import (swgcmp / swgio need numpy)"
if find "$P" -name '__pycache__' -o -name '*.pyc' | grep -q .; then die "bytecode left in the install tree"; fi
echo "[verify_install] OK: $P"
