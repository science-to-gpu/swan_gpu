#!/usr/bin/env bash
# Re-create external/ (pristine SWAN 41.51 source, manuals, official test cases) and verify SHA-256 pins.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BASE="https://swanmodel.sourceforge.io/download/zip"
FILES="swan4151.tar.gz swanuse.pdf swantech.pdf swanimp.pdf refrac.tar.gz shoal.tar.gz slancur.tar.gz ring.tar.gz haringvliet.tar.gz f32harin.tar.gz"
mkdir -p "$ROOT/external/dl" && cd "$ROOT/external/dl"
for f in $FILES; do [[ -f "$f" || -f "../docs/$f" ]] || curl -fsS --max-time 300 -O "$BASE/$f"; done
for f in *.pdf; do [[ -f "$f" ]] && mkdir -p ../docs && mv "$f" ../docs/; done
# verify against the committed pins (pins list archives by basename)
( cd "$ROOT/external" && while read -r sum name; do
    p="dl/$name"; [[ -f "$p" ]] || p="docs/$name"
    echo "$sum  $p" | sha256sum -c --quiet - || { echo "SHA mismatch: $name" >&2; exit 1; }
  done < "$ROOT/oracle/SHA256SUMS" )
[[ -d "$ROOT/external/swan4151/swan4151" ]] || { mkdir -p "$ROOT/external/swan4151"; tar -xzf swan4151.tar.gz -C "$ROOT/external/swan4151"; }
for t in refrac shoal slancur ring haringvliet f32harin; do
  [[ -d "$ROOT/external/testcases/$t" ]] || { mkdir -p "$ROOT/external/testcases/$t"; tar -xzf "$t.tar.gz" -C "$ROOT/external/testcases/$t"; }
done
echo "external/ ready (SHA-256 verified)"
