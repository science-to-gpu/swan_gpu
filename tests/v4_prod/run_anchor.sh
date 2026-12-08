#!/usr/bin/env bash
# V4-PROD Layer-1 anchor run (lane m1b-v4-prod; CPU only, no GPU command).
# Usage: tests/v4_prod/run_anchor.sh <case> <variant> <outdir> [nestbnd-override]   (env V4_STRIP_BLOCK=auto|0|1,
#        V4_FORCE_ITERS=N + V4_FORCE_STOPC='DHABS DREL CURVAT' for the forced N+1 Layer-2 run)
# Stages the suite case (caseman.py stage: sha256-verified inputs) into a fresh outdir and runs the attested oracle variant.
# ref64 (-fdefault-real-8): SWAN 41.51's MATLAB/VTK BLOCK writers abort under REAL*8 (exit 2 at "processing output request",
#   measured [M] on m1b_wind_cap), so every BLOCK command (with its '&' continuation lines) is removed from the staged
#   deck of BOTH twins' Layer-1 comparison basis: the anchor compares the unformatted HOTFILE (AC2 in the variant's own
#   real kind) and the formatted TABLE/SPEC/NESTOUT files.  Output requests are evaluated after COMPUTE and never
#   change the solve; the serial32 run keeps the pristine deck (its hotfile is the attested F1 reference) and
#   build_ref64_cache.py proves on every anchor that the deck edit leaves the serial hotfile byte-identical.
# nestbnd-override: path of a parent NESTOUT file replacing the staged frozen one (ref64 parent -> ref64 nest chain).
# GPU candidate (lane m1b-v4-prod-gpu): V4_EXE=<hosted swangpu> runs that executable instead of oracle/build/<variant>/swan.exe
#   (variant name `gpu`, pristine deck unless V4_STRIP_BLOCK=1); the caller sets SWG_BACKEND=cuda SWG_FALLBACK=none
#   SWG_ADMIT=implemented and wraps the call in scripts/gpu_run.sh.  run.json then records the swg_run.jsonl attestation
#   (fp_profile / backend / binary of the run record and every dispatch, non-finite counters, iterations) and the DSO the
#   executable resolves (ldd), so every candidate run is attested individually (v4_gpu.py run-attest).
set -euo pipefail
export LC_ALL=C
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
source "$ROOT/scripts/host.sh" >/dev/null
CASE="$1"; V="$2"; OUT="$3"; NB="${4:-${V4_NESTBND:-}}"; STRIP="${V4_STRIP_BLOCK:-auto}"
EXE="${V4_EXE:-$ROOT/oracle/build/$V/swan.exe}"; EXE="$(readlink -f "$EXE")"; [[ -x "$EXE" ]] || { echo "[run_anchor] no $EXE" >&2; exit 2; }
[[ ! -e "$OUT" ]] || { echo "[run_anchor] $OUT exists (fresh dir required)" >&2; exit 2; }
python3 "$ROOT/oracle/tools/caseman.py" stage "$CASE" "$OUT" >/dev/null
cd "$OUT"
if [[ -n "${V4_DECK:-}" ]]; then
  # lane m1b-f1-v4-ratify: registered deck override (the 0-degree rotation companion tests/v4_prod/rot0/INPUT.swn staged
  # with the base case's verified inputs); the deck's SHA-256 must equal the registered V4_DECK_SHA256 (never a free edit)
  [[ "$(sha256sum "$V4_DECK" | cut -d' ' -f1)" == "${V4_DECK_SHA256:?V4_DECK needs V4_DECK_SHA256}" ]] || { echo "[run_anchor] V4_DECK hash mismatch" >&2; exit 2; }
  cp -f -- "$V4_DECK" INPUT; echo "deck_override ${V4_DECK_SHA256}" >> .v4_deck_edit
fi
if [[ "$STRIP" == 1|| ( "$STRIP" == auto && "$V" == ref64 ) ]]; then
  awk 'BEGIN{skip=0} { if (skip) { skip = ($0 ~ /&[ \t]*$/); next }
       if (toupper($1) == "BLOCK") { skip = ($0 ~ /&[ \t]*$/); next } print }' INPUT > INPUT.v4 && mv INPUT.v4 INPUT
  echo "block_stripped" > .v4_deck_edit
fi
if [[ -n "${V4_FORCE_ITERS:-}" ]]; then
  # forced N+1 (Layer 2 STOPC margin): NPNTS 100 with the deck's own DREL/DHABS/CURVAT (from the serial run's effective
  # options) cannot be met by every wet point, so SWAN runs exactly V4_FORCE_ITERS iterations; the solve of iterations
  # 1..N is the free run's (the criterion only decides when to stop)
  # lane m1b-f1-v4-ratify: V4_FORCE_REPLACE_NUM=1 registers the forced transform for a deck that carries its own NUM line
  # (the rotation decks: NUM STOPC 0.005 0.01 0.005 99.5 STAT 15): that ONE line is replaced in place by the forced line
  if grep -qiE '^[[:space:]]*NUM[[:space:]]' INPUT; then
    [[ "${V4_FORCE_REPLACE_NUM:-0}" == 1 && $(grep -ciE '^[[:space:]]*NUM[[:space:]]' INPUT) == 1 ]] || { echo "[run_anchor] deck already has NUM: forced transform not registered" >&2; exit 2; }
    awk -v line="NUM STOPC ${V4_FORCE_STOPC:?} ${V4_FORCE_NPNTS:-100.} STAT ${V4_FORCE_ITERS}" 'toupper($1)=="NUM" {print line; next} {print}' INPUT > INPUT.v4 && mv INPUT.v4 INPUT
    echo "forced_iterations ${V4_FORCE_ITERS} stopc ${V4_FORCE_STOPC} npnts ${V4_FORCE_NPNTS:-100.} replace_num" >> .v4_deck_edit
  else
  # V4_FORCE_NPNTS (default 100.): the Layer-4a 100-iteration stress uses 101. -- SWAN reads NPNTS without a range check
  # (swanpre1.ftn:1971 INREAL 'UNC') and stops only when ACCUR .GE. PNUMS(4) (swancom1.ftn:2353), so 101 % can never be met
  # and exactly V4_FORCE_ITERS iterations run even after convergence (with 100. haringvliet01 stops at iteration 26 [M])
  awk -v line="NUM STOPC ${V4_FORCE_STOPC:?} ${V4_FORCE_NPNTS:-100.} STAT ${V4_FORCE_ITERS}" 'BEGIN{d=0} toupper($1)=="COMPUTE" && !d {print line; d=1} {print}' INPUT > INPUT.v4 && mv INPUT.v4 INPUT
  echo "forced_iterations ${V4_FORCE_ITERS} stopc ${V4_FORCE_STOPC}${V4_FORCE_NPNTS:+ npnts ${V4_FORCE_NPNTS}}" >> .v4_deck_edit
  fi
fi
if [[ -n "$NB" ]]; then
  f=$(python3 -c "import sys;sys.path.insert(0,sys.argv[2]);import v4lib as L;d=L.load_strict(sys.argv[1]);print([i['name'] for i in d['inputs'] if i['name'].startswith('nestbnd')][0])" "$ROOT/tests/cases/$CASE/case.json" "$ROOT/tests/v4_prod")
  cp -f -- "$NB" "$f"; echo "nestbnd_override $(sha256sum "$f" | cut -d' ' -f1)" >> .v4_deck_edit
fi
TMO=$(python3 "$ROOT/oracle/tools/caseman.py" get "$CASE" timeout_s)
ulimit -c 0
t0=$(date +%s.%N); rc=0
timeout "$TMO" nice -n 19 taskset -c "$SWG_CPUS" "$EXE" > console.log 2>&1 || rc=$?
t1=$(date +%s.%N)
export V4_HERE="$ROOT/tests/v4_prod"
LDD=""; [[ -n "${V4_EXE:-}" ]] && LDD="$(ldd "$EXE" 2>/dev/null | sed -n 's/^[[:space:]]*\(libswg_host[^ ]*\) => \([^ ]*\) .*/\1=\2/p' | tr '\n' ' ')"
python3 - "$CASE" "$V" "$rc" "$t0" "$t1" "$EXE" "${V4_EXE:+hosted}" "$LDD" <<'PY'
import hashlib, json, os, re, sys
sys.path.insert(0, os.environ["V4_HERE"])
import v4lib as L
case, v, rc, t0, t1, exe, hosted, ldd = sys.argv[1:]
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
pr = open("PRINT", errors="replace").read() if os.path.exists("PRINT") else ""
acc = [[float(a), float(b)] for a, b in re.findall(r"accuracy OK in\s+([0-9.]+) % of wet grid points \(\s*([0-9.]+) % required", pr)]
doc = {"case": case, "variant": v, "exit_code": int(rc), "norm_end": os.path.exists("norm_end"), "wall_s": round(float(t1) - float(t0), 3),
       "exe_sha256": sha(exe), "deck_sha256": sha("INPUT"), "deck_edit": open(".v4_deck_edit").read().split("\n") if os.path.exists(".v4_deck_edit") else [],
       "iterations": max([int(x) for x in re.findall(r"iteration\s+([0-9]+); sweep", open("console.log", errors="replace").read())] or [0]),
       "accuracy_log": acc, "severe": pr.count("Severe error"),
       "outputs": {f: sha(f) for f in sorted(os.listdir(".")) if f not in ("PRINT", "INPUT", "swaninit", "norm_end", "console.log", "run.json", ".swg_staged", ".v4_deck_edit") and os.path.isfile(f) and os.path.getsize(f) < 2 ** 31}}
if hosted:
    # per-run attestation from swg_run.jsonl (tests/v4_prod/v4_gpu.py attest_run: one run record + >= 1 dispatch, every one
    # fp_profile == V4_EXPECT_FP (default prod) on backend cuda, validation binary, finite solve, no dispatch error)
    import v4_gpu as G
    want = os.environ.get("V4_EXPECT_FP", "prod")
    aok, aev = G.attest_run(".", want)
    recs = []
    try:                                                            # r1 (Neon Pass-1 A1): strict JSON (duplicate keys, NaN, 1e309)
        recs = G.read_records(".") if os.path.exists("swg_run.jsonl") else []
    except (ValueError, OSError):
        recs = []
    disp = [r for r in recs if r.get("type") == "dispatch"]
    aev["ldd_swg"] = ldd.split()
    aev["env"] = {k: os.environ.get(k) for k in ("SWG_BACKEND", "SWG_FALLBACK", "SWG_ADMIT")}
    aev["blockers"] = sorted({b for r in disp for b in (r.get("blockers") or [])})
    aev["reason"] = [r.get("reason") for r in disp]
    lib_ok = (any(x.startswith(f"libswg_host_{want}.so=") for x in aev["ldd_swg"]) if want != "strict"
              else any(x.startswith("libswg_host.so=") for x in aev["ldd_swg"]))
    doc["hosted"] = aev
    # r1 (Neon Pass-1 A2): not_admitted only when EVERY dispatch was cleanly refused by the feature gate under SWG_FALLBACK=none
    # (gpu_admitted false, backend fortran, advance_status SWG_ERR_NO_FALLBACK, no solve); a partial / crashed / abandoned
    # dispatch is an attestation failure
    if G.refusal_records(recs, want):
        doc["status"] = "not_admitted: " + "; ".join(x for x in aev["reason"] if isinstance(x, str) and x)
    elif not (aok and lib_ok):
        doc["status"] = "attest_fail: " + json.dumps({k: aev.get(k) for k in ("run_fp_profile", "dispatch_fp_profile", "backends", "non_finite", "ldd_swg", "errors")}, allow_nan=False)[:400]
L.dump(doc, "run.json")
print(f"[run_anchor] {case} {v} rc={rc} norm_end={doc['norm_end']} it={len(acc)} wall={doc['wall_s']} status={doc.get('status', 'ok')}")
sys.exit(0 if doc.get("status", "ok") == "ok" else 4)
PY
[[ "$rc" == 0 && -e norm_end && -s swg_final.hot ]]
