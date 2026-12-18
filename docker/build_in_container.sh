#!/usr/bin/env bash
# Builder-stage script of docker/Dockerfile (runs inside the CUDA devel image, source tree at /opt/swan_gpu/src).
# Inputs (build args exported by the Dockerfile): SWG_PRESET (cuda|cpu), SWG_CUDA_ARCH, SWG_VALIDATED_CUDA_ARCHS,
# SWG_WITH_ORACLE (0|1), SWG_JOBS, SWAN_ALLOW_FETCH (0|1), SWAN_TARBALL_URL, SWAN_TARBALL_SHA256, SWG_SOURCE_COMMIT.
# Output: the relocatable install tree /opt/swan_gpu/install (copied into the runtime stage as /opt/swan_gpu):
#   bin/swangpu bin/swg-serve bin/swg-replay lib/libswg_host.so          RELEASE (strict, gpu-validated rows only)
#   val/bin/swangpu val/bin/swg-serve val/lib/libswg_host.so             VALIDATION (SWG_ADMIT=implemented honoured)
#   oracle/swan.exe oracle/serial.fingerprint                            pristine serial SWAN 41.51 (SWG_WITH_ORACLE=1)
#   tools/{swg-batch,swg_batch,swg_viz,swgcmp,swgio}  share/verify_install.sh  share/doc/  BUILD_INFO.json
# Every step fails closed. Nothing here edits the pristine SWAN source: host/build_host.sh and scripts/build_oracle.sh
# patch fresh copies.
set -euo pipefail
export LC_ALL=C
SRC=/opt/swan_gpu/src
BUILD_ROOT=/opt/swan_gpu/build
INST=/opt/swan_gpu/install
PIN_SHA256=325c229f3dde0b812db4ec9ae6fa1cd4086d2109562c389576590ce8f94b26bb   # oracle/SHA256SUMS swan4151.tar.gz

die() { echo "[swan_gpu docker] ERROR: $*" >&2; exit 1; }
log() { echo "[swan_gpu docker] $*"; }

: "${SWG_PRESET:=cuda}" "${SWG_CUDA_ARCH:=61}" "${SWG_VALIDATED_CUDA_ARCHS:=61;120}" "${SWG_WITH_ORACLE:=1}"
: "${SWG_JOBS:=4}" "${SWAN_ALLOW_FETCH:=1}" "${SWG_SOURCE_COMMIT:=unknown}"
: "${SWAN_TARBALL_URL:=https://swanmodel.sourceforge.io/download/zip/swan4151.tar.gz}"
: "${SWAN_TARBALL_SHA256:=$PIN_SHA256}"
case "$SWG_PRESET" in cuda|cpu) ;; *) die "SWG_PRESET must be cuda or cpu (got '$SWG_PRESET')" ;; esac
[[ "$SWG_CUDA_ARCH" =~ ^[0-9]{2,3}$ ]] || die "SWG_CUDA_ARCH must be a compute capability like 61, 86, 89, 90, 120"
[[ "$SWG_VALIDATED_CUDA_ARCHS" =~ ^[0-9]{2,3}(\;[0-9]{2,3})*$ ]] || die "SWG_VALIDATED_CUDA_ARCHS must look like '61;120'"
[[ "$SWG_WITH_ORACLE" =~ ^[01]$ && "$SWAN_ALLOW_FETCH" =~ ^[01]$ ]] || die "SWG_WITH_ORACLE / SWAN_ALLOW_FETCH must be 0 or 1"
[[ "$SWG_JOBS" =~ ^[1-9][0-9]{0,2}$ ]] || die "SWG_JOBS must be a positive integer"
[[ "$SWG_SOURCE_COMMIT" =~ ^[0-9A-Za-z._+-]{1,64}$ ]] || die "SWG_SOURCE_COMMIT has unexpected characters"
[[ "$SWAN_TARBALL_URL" =~ ^https:// ]] || die "SWAN_TARBALL_URL must be an https:// URL"
if [[ "$SWAN_TARBALL_SHA256" != "$PIN_SHA256" ]]; then
  die "SWAN_TARBALL_SHA256 build arg '$SWAN_TARBALL_SHA256' != pinned SWAN 41.51 $PIN_SHA256 (the pin is not a build option)"
fi
cd "$SRC"

# ---- 1. pristine SWAN 41.51 tarball: pre-staged external/dl/swan4151.tar.gz or fetched; SHA-256 pinned twice
pin_file="$(awk '$2 == "swan4151.tar.gz" {print $1}' oracle/SHA256SUMS)"
[[ "$pin_file" == "$PIN_SHA256" ]] || die "oracle/SHA256SUMS swan4151.tar.gz pin '$pin_file' != $PIN_SHA256"
[[ -L external ]] && rm -f external   # a worktree symlink copied from the context points nowhere inside the image
tarball=""
if [[ -f external/dl/swan4151.tar.gz && ! -L external/dl/swan4151.tar.gz ]]; then
  tarball="$SRC/external/dl/swan4151.tar.gz"; log "using pre-staged external/dl/swan4151.tar.gz"
elif [[ "$SWAN_ALLOW_FETCH" == 1 ]]; then
  mkdir -p /tmp/swan_dl
  log "fetching $SWAN_TARBALL_URL"
  curl -fsSL --proto '=https' --tlsv1.2 --retry 3 --max-time 900 -o /tmp/swan_dl/swan4151.tar.gz "$SWAN_TARBALL_URL" \
    || die "download of $SWAN_TARBALL_URL failed (pre-stage external/dl/swan4151.tar.gz instead)"
  tarball=/tmp/swan_dl/swan4151.tar.gz
else
  die "external/dl/swan4151.tar.gz is not in the build context and SWAN_ALLOW_FETCH=0"
fi
got="$(sha256sum "$tarball" | cut -d' ' -f1)"
[[ "$got" == "$PIN_SHA256" ]] || die "swan4151.tar.gz sha256 $got != pinned $PIN_SHA256 (refusing to build)"
rm -rf -- "$SRC/external/swan4151"
mkdir -p "$SRC/external/swan4151"
tar -xzf "$tarball" -C "$SRC/external/swan4151" --no-same-owner   # root in a container must not chown to the tarball uids
[[ -f "$SRC/external/swan4151/swan4151/platform.pl" ]] || die "tarball did not unpack to external/swan4151/swan4151"
rm -rf -- /tmp/swan_dl

# ---- 2. toolchain environment for scripts/host.sh (no conda prefix inside the image)
export SWG_ENV=/nonexistent SWG_DATA=/tmp/swg_data SWG_CUDA_ARCH SWG_CPUS="0" SWG_CPUS_TIMING="0"
export CUDA_HOME=/usr/local/cuda CUDAHOSTCXX=/usr/bin/g++-14 CMAKE_CUDA_ARCHITECTURES="${SWG_CUDA_ARCH}-real"
unset FC   # SWAN 41.51 platform.pl rejects FC set to a full path
for t in g++ gfortran cmake ninja python3 patchelf; do command -v "$t" > /dev/null || die "missing tool $t"; done
B="$BUILD_ROOT/$SWG_PRESET"
cfg=(--preset "$SWG_PRESET" -B "$B" "-DSWG_VALIDATED_CUDA_ARCHS=$SWG_VALIDATED_CUDA_ARCHS")
if [[ "$SWG_PRESET" == cuda ]]; then
  [[ -x "$CUDA_HOME/bin/nvcc" ]] || die "no nvcc in $CUDA_HOME (CUDA_BASE must be a -devel image)"
  cfg+=("-DSWG_CUDA_ARCH=$SWG_CUDA_ARCH")
fi
log "configure: cmake ${cfg[*]}"
cmake "${cfg[@]}" > "$BUILD_ROOT.configure.log" 2>&1 || { tail -40 "$BUILD_ROOT.configure.log" >&2; die "cmake configure failed"; }
grep -E "SWG_VALIDATED_CUDA_ARCHS_OK=" "$BUILD_ROOT.configure.log" || true

# ---- 3. release + validation binaries (only the shipped targets, not the test suite)
targets=(swg_host swangpu swangpu_val swg-serve swg-serve_val swg-replay)
log "build: ${targets[*]} (-j $SWG_JOBS)"
cmake --build "$B" -j "$SWG_JOBS" --target "${targets[@]}" > "$BUILD_ROOT.build.log" 2>&1 \
  || { tail -60 "$BUILD_ROOT.build.log" >&2; die "build failed"; }
if grep -nE '(^|[^-])[Ww]arning:' "$BUILD_ROOT.build.log" | grep -v 'nvcc warning : Support for offline compilation for architectures prior to' ; then
  die "compiler warnings in the build log (the project builds with 0 warnings)"
fi
for f in host/swangpu val/host/swangpu swg-serve swg-serve_val swg-replay libswg_host.so; do
  [[ -f "$B/$f" ]] || die "missing build output $B/$f"
done

# ---- 4. pristine serial SWAN 41.51 oracle (same gfortran, flags -O, attested compile lines)
if [[ "$SWG_WITH_ORACLE" == 1 ]]; then
  log "building the pristine serial SWAN 41.51 oracle"
  bash scripts/build_oracle.sh serial > "$BUILD_ROOT.oracle.log" 2>&1 || { tail -30 "$BUILD_ROOT.oracle.log" >&2; die "oracle build failed"; }
fi

# ---- 5. relocatable install tree (RUNPATH $ORIGIN/../lib; no build-machine path in any ELF)
rm -rf -- "$INST"
mkdir -p "$INST"/{bin,lib,val/bin,val/lib,oracle,tools,share/doc}
needed_host() { readelf -d "$1" | sed -n 's/.*Shared library: \[\(libswg_host[^]]*\)\].*/\1/p'; }
[[ "$(needed_host "$B/host/swangpu")" == libswg_host.so ]] || die "release swangpu does not link libswg_host.so"
[[ "$(needed_host "$B/val/host/swangpu")" == libswg_host.so ]] || die "validation swangpu does not link libswg_host.so"
val_lib="$(readlink -f "$B/val/host/swangpu" | xargs dirname)"
val_dso=""
for d in "$B/val" "$val_lib/.."; do [[ -f "$d/libswg_host.so" ]] && { val_dso="$(readlink -f "$d/libswg_host.so")"; break; }; done
[[ -n "$val_dso" && "$val_dso" != "$(readlink -f "$B/libswg_host.so")" ]] || die "cannot locate the validation libswg_host.so"
install -m 0755 "$B/host/swangpu" "$INST/bin/swangpu"
install -m 0755 "$B/swg-serve" "$INST/bin/swg-serve"
install -m 0755 "$B/swg-replay" "$INST/bin/swg-replay"
install -m 0755 "$B/libswg_host.so" "$INST/lib/libswg_host.so"
install -m 0755 "$B/val/host/swangpu" "$INST/val/bin/swangpu"
install -m 0755 "$B/swg-serve_val" "$INST/val/bin/swg-serve"
install -m 0755 "$val_dso" "$INST/val/lib/libswg_host.so"
for e in "$INST/bin/swangpu" "$INST/bin/swg-serve" "$INST/bin/swg-replay" "$INST/val/bin/swangpu" "$INST/val/bin/swg-serve"; do
  patchelf --set-rpath '$ORIGIN/../lib' "$e"
done
patchelf --set-rpath '$ORIGIN' "$INST/lib/libswg_host.so"
patchelf --set-rpath '$ORIGIN' "$INST/val/lib/libswg_host.so"
if [[ "$SWG_WITH_ORACLE" == 1 ]]; then
  install -m 0755 oracle/build/serial/swan.exe "$INST/oracle/swan.exe"
  install -m 0644 oracle/build/serial.fingerprint "$INST/oracle/serial.fingerprint"
fi
for t in swg_batch swg_viz swgcmp swgio; do cp -r "tools/$t" "$INST/tools/$t"; done
install -m 0755 tools/swg-batch "$INST/tools/swg-batch"
ln -s ../tools/swg-batch "$INST/bin/swg-batch"
find "$INST/tools" -name __pycache__ -prune -exec rm -rf {} +
install -m 0644 LICENSE NOTICE VERSION oracle/SHA256SUMS "$INST/share/doc/"
install -m 0644 docker/README.md "$INST/share/doc/DOCKER.md"
install -m 0755 docker/verify_install.sh "$INST/share/verify_install.sh"

# ---- 6. provenance record
version="$(tr -d '\n' < VERSION)"
nvcc_v="none"
[[ "$SWG_PRESET" == cuda ]] && nvcc_v="$("$CUDA_HOME/bin/nvcc" --version | sed -n 's/.*release \([0-9.]*\).*/\1/p' | head -1)"
validated_ok="$(sed -n 's/^SWG_VALIDATED_CUDA_ARCHS_OK:INTERNAL=//p' "$B/CMakeCache.txt")"
{
  printf '{\n  "schema": "swan_gpu-container-build/1",\n  "version": "%s",\n  "source_commit": "%s",\n' "$version" "$SWG_SOURCE_COMMIT"
  printf '  "preset": "%s",\n  "cuda_arch": "%s",\n  "validated_cuda_archs": "%s",\n' "$SWG_PRESET" "$SWG_CUDA_ARCH" "$SWG_VALIDATED_CUDA_ARCHS"
  printf '  "validated_cuda_archs_ok": %s,\n  "nvcc": "%s",\n' "${validated_ok:-null}" "$nvcc_v"
  printf '  "gxx": "%s",\n  "gfortran": "%s",\n' "$(g++ --version | head -1)" "$(gfortran --version | head -1)"
  printf '  "swan4151_tarball_sha256": "%s",\n  "oracle_built": %s,\n  "files_sha256": {\n' "$PIN_SHA256" \
    "$([[ "$SWG_WITH_ORACLE" == 1 ]] && echo true || echo false)"
  first=1
  while IFS= read -r f; do
    [[ $first == 1 ]] || printf ',\n'
    first=0
    printf '    "%s": "%s"' "${f#"$INST"/}" "$(sha256sum "$f" | cut -d' ' -f1)"
  done < <(find "$INST/bin" "$INST/lib" "$INST/val" "$INST/oracle" -type f | sort)
  printf '\n  }\n}\n'
} > "$INST/BUILD_INFO.json"
PYTHONDONTWRITEBYTECODE=1 python3 -I -B -c 'import importlib.util as u, sys; s = u.spec_from_file_location("strictjson", sys.argv[2])
m = u.module_from_spec(s); s.loader.exec_module(m); d = m.load_strict(sys.argv[1]); assert d["schema"] == "swan_gpu-container-build/1", d' \
  "$INST/BUILD_INFO.json" "$INST/tools/swgcmp/strictjson.py" || die "BUILD_INFO.json is not strict JSON (duplicate key / NaN / syntax)"
bash "$INST/share/verify_install.sh" "$INST" --no-ldd
rm -rf -- "$BUILD_ROOT" "$SRC/external/swan4151" "$SRC/oracle/build"
log "install tree ready: $INST"
