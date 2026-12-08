#!/usr/bin/env bash
# Lane m1b-nl-triad: build the serial and inst oracles into the lane's SCRATCH directory (never into the
# checkout's oracle/build), from a fresh copy of the pristine source (+ oracle/patches for inst), with the
# pinned flags, and attest them exactly like scripts/build_oracle.sh does. serial must reproduce the pin
# exe_sha256 of cmake/oracle_pin.txt (bbd80445…), else the build fails.
# Usage: tests/m1b_nl/build_oracles.sh <outdir>      (outdir under $SWG_DATA)
set -euo pipefail
export LC_ALL=C
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
source "$ROOT/scripts/host.sh"
OUT="${1:?usage: build_oracles.sh <outdir>}"
case "$OUT" in "$SWG_DATA"/*) ;; *) echo "outdir must be under \$SWG_DATA" >&2; exit 2 ;; esac
SRC="$ROOT/external/swan4151/swan4151"; [[ -d "$SRC" ]] || { echo "pristine source missing" >&2; exit 2; }
PIN="$(grep '^exe_sha256: ' "$ROOT/cmake/oracle_pin.txt" | cut -d' ' -f2)"
mkdir -p "$OUT"
for V in serial inst; do
  B="$OUT/$V"
  if [[ -d "$B" ]]; then rm -rf -- "${OUT:?}/$V"; fi
  cp -r "$SRC" "$B"
  ( cd "$B"
    perl platform.pl >/dev/null
    if [[ "$V" == inst ]]; then
      n=0; for p in "$ROOT"/oracle/patches/*.patch; do patch -p1 < "$p" >/dev/null; n=$((n+1)); done
      [[ "$n" -gt 0 ]] || { echo "inst: no patches" >&2; exit 1; }
    fi
    nice -n 19 taskset -c "$SWG_CPUS" make ser FLAGS_OPT="-O" > "$OUT/$V.build.log" 2>&1 || { tail -20 "$OUT/$V.build.log" >&2; exit 1; }
    [[ -x swan.exe ]] || { echo "$V: no swan.exe" >&2; exit 1; }
    bad="$(grep -E '^gfortran .* -c ' "$OUT/$V.build.log" | grep -vcF -- "-O " || true)"
    [[ "$bad" == 0 ]] || { echo "$V: attestation failed ($bad compile lines without -O)" >&2; exit 1; }
    sha="$(sha256sum swan.exe | cut -d' ' -f1)"
    { echo "variant: $V"; echo "flags: -O"; echo "compiler: $(gfortran --version | head -1)";
      echo "patches_sha256: $(cat "$ROOT"/oracle/patches/*.patch | sha256sum | cut -d' ' -f1)";
      echo "exe_sha256: $sha"; } > "$OUT/$V.fingerprint"
    if [[ "$V" == serial && "$sha" != "$PIN" ]]; then echo "serial exe $sha != pin $PIN" >&2; exit 1; fi
    # keep only the executable (+ objects are not needed): the source copy is scratch
    find . -maxdepth 1 -type f \( -name '*.o' -o -name '*.mod' -o -name '*.f' -o -name '*.f90' -o -name '*.ftn' -o -name '*.ftn90' \) -delete
  )
  echo "[build_oracles] $V $(grep exe_sha256 "$OUT/$V.fingerprint")"
done
