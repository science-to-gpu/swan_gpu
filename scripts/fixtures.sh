#!/usr/bin/env bash
# Rebuild and verify the savepoint fixtures named by the manifests in tests/oracle/fixtures/ (all, or the given names).
#   scripts/fixtures.sh [name ...]                 rebuild + verify
#   scripts/fixtures.sh make <name> <case> [K=V…] [--require phase,…]  new fixture (selection = SWG_SP_* keys without
#                                                  the prefix; --require: SWOMPU phases the fixture must exercise)
#   scripts/fixtures.sh census <name> [--require phase,…]   add / refresh the branch census of an existing fixture
# Fixtures live under $SWG_FIXTURE_ROOT (default $SWG_DATA/fixtures/<id>/, scripts/host.sh), never in git.  Needs the `inst`
# oracle (scripts/build_oracle.sh inst).  See oracle/tools/fixture.py.
set -euo pipefail
export LC_ALL=C
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/scripts/host.sh"
PY="${SWG_PY:-python3}"
[[ -x "$ROOT/oracle/build/inst/swan.exe" ]] || "$ROOT/scripts/build_oracle.sh" inst >/dev/null
if [[ "${1:-}" == make || "${1:-}" == path || "${1:-}" == census ]]; then exec "$PY" "$ROOT/oracle/tools/fixture.py" "$@"; fi
exec "$PY" "$ROOT/oracle/tools/fixture.py" rebuild "$@"
