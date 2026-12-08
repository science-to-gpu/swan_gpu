#!/usr/bin/env bash
# Relocatable runtime packager for SWAN_GPU (ADR-0002 §5 row 9, ADR-0006 §4).
# Usage: scripts/install_runtime.sh <build-dir> <prefix>
#
# Produces a self-contained, fully relocatable tree:
#   <prefix>/bin/swangpu          (linked against $ORIGIN/../lib/libswg_host.so, strict)
#   <prefix>/bin/swangpu_prod     (linked against $ORIGIN/../lib/libswg_host_prod.so, prod)
#   <prefix>/bin/swg-replay       (D1 field replay tool, $ORIGIN/../lib)
#   <prefix>/lib/libswg_host.so   (strict release DSO, $ORIGIN, ZERO hooks/spill)
#   <prefix>/lib/libswg_host_prod.so (prod release DSO, $ORIGIN, ZERO hooks/spill)
#   <prefix>/lib/<bundled runtime shared libs: libgfortran/libquadmath/libgcc_s/libcudart>
#
# ZERO Fortran recompilation (links prebuilt .o files from <build-dir>/host/src),
# ZERO patchelf dependency, ZERO build-machine RPATH/RUNPATH strings in any installed ELF!
set -euo pipefail
export LC_ALL=C

if [[ $# -ne 2 ]]; then
  echo "usage: $0 <build-dir> <prefix>" >&2
  exit 2
fi

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/scripts/host.sh"

BUILD_DIR="$(readlink -f "$1")"
PREFIX="$(readlink -m "$2")"
HOST_SRC="$BUILD_DIR/host/src"

[[ -d "$BUILD_DIR" ]] || { echo "install_runtime: missing build dir '$BUILD_DIR'" >&2; exit 1; }
[[ -f "$BUILD_DIR/libswg_host.so" ]] || { echo "install_runtime: missing $BUILD_DIR/libswg_host.so" >&2; exit 1; }
[[ -f "$BUILD_DIR/libswg_host_prod.so" ]] || { echo "install_runtime: missing $BUILD_DIR/libswg_host_prod.so" >&2; exit 1; }
[[ -x "$BUILD_DIR/swg-replay" ]] || { echo "install_runtime: missing $BUILD_DIR/swg-replay" >&2; exit 1; }
[[ -d "$HOST_SRC" && -f "$HOST_SRC/Makefile" ]] || { echo "install_runtime: missing compiled Fortran host objects in $HOST_SRC (build swangpu first)" >&2; exit 1; }

mkdir -p "$PREFIX/bin" "$PREFIX/lib"

# 1. Install release DSOs and swg-replay via CMake (sets clean $ORIGIN / $ORIGIN/../lib RUNPATH and strips build RPATH)
cmake --install "$BUILD_DIR" --prefix "$PREFIX" > /dev/null

# 2. Bundle non-system runtime shared libraries (Fortran runtime + CUDA runtime when needed)
bundle_lib() {
  local soname="$1"
  local found=""
  for dir in "$SWG_ENV/conda/lib" /usr/local/cuda/lib64 /usr/local/cuda-12/lib64 /usr/lib64 /lib64; do
    if [[ -e "$dir/$soname" ]]; then
      found="$dir/$soname"
      break
    fi
  done
  if [[ -z "$found" ]]; then
    # Fallback: resolve via ldd on existing build binaries
    found="$(ldd "$BUILD_DIR/host/swangpu" "$BUILD_DIR/libswg_host.so" 2>/dev/null | awk -v s="$soname" '$1 == s && $3 ~ /^\// { print $3; exit }')"
  fi
  if [[ -n "$found" && -e "$found" ]]; then
    cp -L "$found" "$PREFIX/lib/$soname"
    chmod 0755 "$PREFIX/lib/$soname"
  else
    echo "install_runtime: WARNING: could not locate $soname" >&2
  fi
}

bundle_lib "libgfortran.so.5"
bundle_lib "libquadmath.so.0"
bundle_lib "libgcc_s.so.1"
bundle_lib "libstdc++.so.6"

# Bundle libcudart if libswg_host.so depends on it
CUDART_SO="$(readelf -d "$PREFIX/lib/libswg_host.so" | sed -n 's/.*Shared library: \[\(libcudart\.so[^]]*\)\].*/\1/p' | head -1 || true)"
if [[ -n "$CUDART_SO" ]]; then
  bundle_lib "$CUDART_SO"
fi

# 3. Link swangpu (strict) and swangpu_prod (prod) from already-compiled .o files WITHOUT conda's hardcoded -rpath
TMPDIR_SPECS="$(mktemp -d)"
trap 'rm -rf -- "$TMPDIR_SPECS"' EXIT
NORPATH_SPECS="$TMPDIR_SPECS/norpath.specs"
GCC_DIR="$(dirname "$(gfortran -print-libgcc-file-name)")"
if [[ -f "$GCC_DIR/conda.specs" ]]; then
  # Conda's gcc driver loads conda.specs last, injecting "-rpath <conda>/lib" into *link_command.
  # Override *link_command with the exact same spec minus "-rpath <dir>" (keeping -rpath-link & -L).
  sed -E 's|-rpath [^ }]+||g' "$GCC_DIR/conda.specs" > "$NORPATH_SPECS"
else
  gfortran -dumpspecs | sed -E 's|-rpath [^ }]+||g' > "$NORPATH_SPECS"
fi

GF_WRAP="$TMPDIR_SPECS/gfortran_norpath"
cat > "$GF_WRAP" <<EOF
#!/usr/bin/env bash
exec gfortran -specs="$NORPATH_SPECS" "\$@"
EOF
chmod 0755 "$GF_WRAP"

link_host_exe() {
  local exe_name="$1"
  local lib_flag="$2"
  local out_exe="$PREFIX/bin/$exe_name"
  local link_log="$TMPDIR_SPECS/${exe_name}.link.log"
  local link_rsp="$TMPDIR_SPECS/${exe_name}.rsp"
  rm -f -- "$out_exe"
  # Use a response file so $ORIGIN is never mangled by recursive make / subshell expansion.
  cat > "$link_rsp" <<EOF
-L$PREFIX/lib
$lib_flag
-Wl,--enable-new-dtags
-Wl,-rpath,\$ORIGIN/../lib
-Wl,--allow-shlib-undefined
EOF
  # Invoke make ser in $HOST_SRC with SWAN_EXE pointing directly into $PREFIX/bin,
  # so ZERO .o files are recompiled and $HOST_SRC is not polluted!
  (
    cd "$HOST_SRC"
    nice -n 19 make ser FLAGS_OPT="-O" \
      F90_SER="$GF_WRAP" \
      SWAN_EXE="$out_exe" \
      LIBS_SER="@$link_rsp" \
      > "$link_log" 2>&1
  ) || { cat "$link_log" >&2; exit 1; }
  local recompiles
  recompiles="$(grep -cE ' -c ' "$link_log" || true)"
  if [[ "$recompiles" != "0" ]]; then
    echo "install_runtime: expected 0 Fortran recompiles when linking $exe_name, saw $recompiles" >&2
    exit 1
  fi
  chmod 0755 "$out_exe"
}

link_host_exe "swangpu" "-lswg_host"
link_host_exe "swangpu_prod" "-lswg_host_prod"

# 4. Self-audit: verify ZERO build-machine RPATH/RUNPATH strings in every installed binary and DSO
for elf in "$PREFIX/bin/swangpu" "$PREFIX/bin/swangpu_prod" "$PREFIX/bin/swg-replay" \
           "$PREFIX/lib/libswg_host.so" "$PREFIX/lib/libswg_host_prod.so"; do
  [[ -e "$elf" ]] || { echo "install_runtime: missing output $elf" >&2; exit 1; }
  rpath_lines="$(readelf -d "$elf" | grep -E 'RPATH|RUNPATH' || true)"
  if [[ -z "$rpath_lines" ]]; then
    echo "install_runtime: $elf has no RUNPATH!" >&2
    exit 1
  fi
  if echo "$rpath_lines" | grep -qE '/home/|/usr/|swan_gpu|conda|cuda'; then
    echo "install_runtime: $elf contains non-relocatable build-machine path: $rpath_lines" >&2
    exit 1
  fi
  if ! echo "$rpath_lines" | grep -q '\$ORIGIN'; then
    echo "install_runtime: $elf RUNPATH lacks \$ORIGIN: $rpath_lines" >&2
    exit 1
  fi
done

echo "[install_runtime] installed relocatable runtime to $PREFIX"
ls -lh "$PREFIX/bin/" "$PREFIX/lib/"
