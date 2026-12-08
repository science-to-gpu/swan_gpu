#!/usr/bin/env bash
# Build an oracle variant from a fresh copy of the pristine source and attest what was actually compiled.
# Usage: build_oracle.sh <serial|ref64|ref0|cov|inst>
# Flags are passed as make overrides: `make config` re-runs platform.pl and would overwrite edits to macros.inc.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
V="${1:-serial}"
source "$ROOT/scripts/host.sh"   # compilers (gfortran 14.3) from SWG_ENV; FC stays unset for platform.pl
SRC="$ROOT/external/swan4151/swan4151"; [[ -d "$SRC" ]] || "$ROOT/scripts/fetch_swan.sh"
case "$V" in
  serial|inst) OPT="-O" ;;
  ref64)       OPT="-O -fdefault-real-8 -fdefault-double-8" ;;   # REAL→8 bytes, DOUBLE stays 8 (sensitivity twin, not a proof)
  ref0)        OPT="-O0 -g -fcheck=all -ffpe-trap=invalid,zero" ;;
  cov)         OPT="-O --coverage" ;;
  *) echo "unknown variant $V" >&2; exit 2 ;;
esac
B="$ROOT/oracle/build/$V"
rm -rf -- "$ROOT/oracle/build/$V"; mkdir -p "$ROOT/oracle/build"; cp -r "$SRC" "$B"; cd "$B"
perl platform.pl >/dev/null
if [[ "$V" == inst ]]; then
  n=0; for p in "$ROOT"/oracle/patches/*.patch; do [[ -f "$p" ]] && { patch -p1 < "$p" >/dev/null; n=$((n+1)); }; done
  [[ "$n" -gt 0 ]] || { echo "inst: no patches in oracle/patches" >&2; exit 1; }
fi
LOG="$ROOT/oracle/build/$V.build.log"
nice -n 19 make ser FLAGS_OPT="$OPT" > "$LOG" 2>&1 || { tail -20 "$LOG" >&2; exit 1; }
[[ -x swan.exe ]] || { echo "no swan.exe" >&2; exit 1; }
# attestation: every compile line must carry exactly the requested flags
want="$(echo "$OPT" | tr -s ' ')"
bad="$(grep -E '^gfortran .* -c ' "$LOG" | grep -vcF -- "$want " || true)"
[[ "$bad" == 0 ]] || { echo "attestation failed: $bad compile lines without '$want'" >&2; exit 1; }
{ echo "variant: $V"; echo "flags: $OPT"; echo "compiler: $(gfortran --version | head -1)";
  echo "tarball_sha256: $(grep swan4151.tar.gz "$ROOT/oracle/SHA256SUMS" | cut -d' ' -f1)";
  echo "patches_sha256: $(cat "$ROOT"/oracle/patches/*.patch 2>/dev/null | sha256sum | cut -d' ' -f1)";
  echo "compile_lines: $(grep -cE '^gfortran .* -c ' "$LOG")"; echo "exe_sha256: $(sha256sum swan.exe | cut -d' ' -f1)"; } > "$ROOT/oracle/build/$V.fingerprint"
cat "$ROOT/oracle/build/$V.fingerprint"
