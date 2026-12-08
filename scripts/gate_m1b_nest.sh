#!/usr/bin/env bash
# Gate of lane m1b-canairy-serve (dev-record): exact parent -> nest boundary handoff
# (NESTOUT extraction, SwgNestBnd ASCII/binary) and the warm-context swg-serve daemon.
#
#   scripts/gate_m1b_nest.sh [--resume]
#       -> $SWG_DATA/m1b-canairy-serve/gate/gate.json (+ small per-step JSONs and logs)
#
# Runs from a DETACHED clean checkout of HEAD at $SWG_WT/m1b-canairy-serve-gate (refuses a dirty tree), which is
# removed at the end together with its build directories; the oracle runs live in $SWG_DATA/m1b-canairy-serve/
# gate_work and are deleted case by case by exact path (generate -> check -> delete).
#
# Pass (pre-registered, lane contract):
#   build      serial oracle == pin (cmake/oracle_pin.txt exe_sha256); cpu, cpu-asan and cuda builds of the lane
#              targets; the CUDA objects are built with -Xptxas -warn-spills,-warn-lmem-usage,-Werror; cuobjdump:
#              the extractor kernel has 0 local memory / 0 stack, and the binaries carry 0 PTX (native SASS only)
#   cases      canairy_parent (frozen suite deck) and har-nest (haringvliet01 + two output-only NGRID/NESTOUT
#              requests: a rotated nest crossing land, dry cells and the grid edge; a rotated interior nest) on the
#              serial oracle and the hosted front end (capsule): hosted nest files and hotfile == serial, and the
#              Canairy nest file == the frozen fixture $SWG_DATA/cases/canairy_nest/nestbnd_20260320_06 (sha256)
#   unit       test_nest_unit on cpu, cpu-asan and cuda: 0 failures
#   parity     nest_oracle on 3 nests x {cpu, cpu-asan, cuda}: extraction byte-exact vs the serial NESTOUT file,
#              ASCII and .swnb round trips exact, CUDA status/FACTOR/values bitwise == CPU
#   mutants    >= 4 killed: 1 interpolation weight (corners swapped), 2 freq/dir layout swap, 3 dry-point mask
#              dropped (nest_oracle_mut1..3, cpu: some nest must fail parity), 4 cross-job state bleed (swg-serve_mut4,
#              cpu and cuda: the serve suite must fail with isolation:warm_eq_cold failing)
#   serve      serve_suite.py on cuda (reference: cpu server), cpu and cpu-asan: every check PASS (oracle parity
#              through the daemon, ingest ASCII/.swnb == extraction, token semantics, 12-pair warm chain == cpu
#              reference, warm == cold, no device allocation after setup, >= 60 refused negative requests)
#   r1         (review m2-f1-serve-block-2026-12-06 lane C) on every backend: hotfile binding (same-shape hotfiles
#              with x1.01 / 1-ulp frequencies, shifted / 1-ulp directions, shifted / 1-ulp coordinates, swapped dims,
#              wrong xoffs/yoffs: refused, stats unchanged), confined I/O ('.part' symlink escape, symlinked target,
#              symlinked directory, leaf symlink, fifo, missing dir: nothing outside the roots), refused re-ingest
#              keeps the live token; cuda only: real device OOM in load_parent + plan leaves allocs/bytes/
#              parents/plans and VRAM unchanged, injected fault at every allocation site (swg-serve_fault) of
#              load_parent / plan / ingest leaves no trace; parity additionally requires hotfile_binding_exact
#   disk       scratch removed; lane directory <= 50 MB at the end
#
# CPUs: SWG_CPUS (default 3,9), nice 19, taskset, -j2; every GPU command in ONE scripts/gpu_run.sh call.
# --resume: reuse the gate checkout of the same commit and skip steps whose steps/<name>.ok exists.
set -uo pipefail
export LC_ALL=C
SELF="$(cd "$(dirname "$0")/.." && pwd)"
export SWG_CPUS="${SWG_CPUS:-3,9}" SWG_CPUS_TIMING="${SWG_CPUS_TIMING:-3}"
source "$SELF/scripts/host.sh" || exit 3
LANE=m1b-canairy-serve
GW="$SWG_WT/$LANE-gate"
OUTD="$SWG_DATA/$LANE"
RESUME=0
INSIDE=0
FN=""        # internal: --fn NAME [ARGS]: run one gate function (under `timeout` / the GPU lock) and exit
FN_ARGS=()
if [[ "${1:-}" == --fn ]]; then FN="${2:?}"; FN_ARGS=("${@:3}"); INSIDE=1; set --; fi
for a in "$@"; do
  case "$a" in
    --resume) RESUME=1 ;;
    --inside) INSIDE=1 ;;
    -h|--help) sed -n '2,36p' "$0"; exit 0 ;;
    *) echo "[gate] unknown argument $a" >&2; exit 2 ;;
  esac
done

if [[ $INSIDE == 0 ]]; then
  [[ -z "$(git -C "$SELF" status --porcelain --untracked-files=no)" ]] || { echo "[gate] tree is dirty: commit first" >&2; exit 2; }
  COMMIT="$(git -C "$SELF" rev-parse HEAD)"
  if [[ -e "$GW" ]]; then
    if [[ $RESUME == 1 && "$(git -C "$GW" rev-parse HEAD 2>/dev/null)" == "$COMMIT" ]]; then
      echo "[gate] resuming in $GW"
    else
      echo "[gate] $GW exists (another gate, or use --resume for the same commit)" >&2; exit 2
    fi
  else
    git -C "$SELF" worktree add --detach "$GW" "$COMMIT" > /dev/null || exit 2
    ln -s "$(readlink -f "$SELF/external")" "$GW/external"
  fi
  args=(--inside); [[ $RESUME == 1 ]] && args+=(--resume)
  "$GW/scripts/gate_m1b_nest.sh" "${args[@]}"
  rc=$?
  if [[ $rc -eq 0 || $rc -eq 1 ]]; then   # finished (pass or fail): remove the checkout and its build dirs
    rm -f -- "$GW/external"
    git -C "$SELF" worktree remove --force "$GW" && echo "[gate] removed $GW"
  else
    echo "[gate] interrupted (rc $rc): $GW kept for --resume" >&2
  fi
  exit $rc
fi

# ------------------------------------------------------------------------------------------- inside the checkout
ROOT="$SELF"
cd "$ROOT"
COMMIT="$(git rev-parse --short=12 HEAD)"
G="$OUTD/gate"
W="$OUTD/gate_work"
mkdir -p "$G/logs" "$G/steps" "$G/res"
[[ $RESUME == 1 || -n "$FN" ]] || { rm -f -- "${G:?}"/steps/*.ok "${G:?}"/res/*.json "${G:?}"/logs/*.log "${G:?}/gate.json"; }
rm_run() {   # delete one regenerable run directory by its exact path: closed set of names under the lane's gate_work
  case "$1" in can-serial|can-hosted|har-serial|har-hosted) ;; *) echo "rm_run: refusing '$1'" >&2; return 1 ;; esac
  [[ -n "$SWG_DATA" && "$W" == "$SWG_DATA/m1b-canairy-serve/gate_work" ]] || { echo "rm_run: bad work dir" >&2; return 1; }
  rm -rf -- "${W:?}/${1:?}"
}
[[ -n "$FN" ]] || echo "$COMMIT" > "$G/commit"
RUN=(nice -n 19 taskset -c "$SWG_CPUS")
PY="${SWG_PY:-python3}"
T0=$(date +%s)
echo "[gate] commit $COMMIT, CPUs $SWG_CPUS, results $G"

step() {   # step <name> <timeout_s> <cmd...>: log, rc, wall; .ok marks a finished step for --resume
  local n="$1" tmo="$2"; shift 2
  if [[ $RESUME == 1 && -e "$G/steps/$n.ok" ]]; then echo "[gate] $n: kept (resume)"; return 0; fi
  [[ -e "$SWG_DATA/PAUSE" ]] && { echo "[gate] PAUSE flag: stopping before $n" >&2; exit 3; }
  local t0 t1 rc=0
  t0=$(date +%s.%N)
  if declare -F "$1" > /dev/null; then   # a gate function: re-invoke this script (timeout cannot run a function)
    timeout "$tmo" "$ROOT/scripts/gate_m1b_nest.sh" --fn "$@" > "$G/logs/$n.log" 2>&1 || rc=$?
  else
    timeout "$tmo" "$@" > "$G/logs/$n.log" 2>&1 || rc=$?
  fi
  t1=$(date +%s.%N)
  printf '{"step":"%s","rc":%d,"wall_s":%s}\n' "$n" "$rc" "$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.1f", b-a}')" > "$G/steps/$n.json"
  if [[ $rc == 0 ]]; then touch "$G/steps/$n.ok"; echo "[gate] $n: ok"; else echo "[gate] $n: FAIL rc=$rc (log $G/logs/$n.log)"; fi
  return $rc
}
[[ -n "$FN" ]] && step() { return 0; }   # --fn mode only defines what it needs

# ---- builds
do_build_oracle() {
  "${RUN[@]}" scripts/build_oracle.sh serial || return 1
  local pin have
  pin="$(sed -n 's/^exe_sha256: //p' cmake/oracle_pin.txt)"
  have="$(sha256sum oracle/build/serial/swan.exe | cut -d' ' -f1)"
  echo "serial exe $have pin $pin"
  [[ -n "$pin" && "$pin" == "$have" ]]
}
CPU_T=(swangpu swg-serve nest_oracle test_nest_unit nest_oracle_mut1 nest_oracle_mut2 nest_oracle_mut3 swg-serve_mut4)
do_build_cpu() { cmake --preset cpu > /dev/null && "${RUN[@]}" cmake --build build/cpu -j2 --target "${CPU_T[@]}"; }
do_build_asan() { cmake --preset cpu-asan > /dev/null && "${RUN[@]}" cmake --build build/cpu-asan -j2 --target swg-serve nest_oracle test_nest_unit; }
do_build_cuda() {
  cmake --preset cuda > /dev/null || return 1
  "${RUN[@]}" cmake --build build/cuda -j2 --target swg-serve nest_oracle test_nest_unit swg-serve_mut4 swg-serve_fault || return 1
  # evidence: spills are build errors (-Werror above); record the kernel resources and the PTX census
  local f
  for f in swg-serve nest_oracle swg-serve_mut4 swg-serve_fault; do
    echo "== $f"
    cuobjdump -res-usage "build/cuda/$f" 2>&1 | grep -E "Function|REG:" || return 1
    echo "ptx entries: $(cuobjdump -lptx "build/cuda/$f" 2>&1 | grep -cE '^PTX file +[0-9]+:' || true)"
  done
}
step build_oracle 900 do_build_oracle || exit 1
step build_cpu 3600 do_build_cpu || exit 1
step build_asan 1800 do_build_asan || exit 1
step build_cuda 2400 do_build_cuda || exit 1
[[ -n "$FN" ]] || "$PY" - "$G/logs/build_cuda.log" "$G/res/cuda_resources.json" <<'EOF'
import json, re, sys
t = open(sys.argv[1]).read()
blocks = re.findall(r"== (\S+)\n(.*?)ptx entries: (\d+)", t, re.S)
out = {"spill_or_lmem_warnings": len(re.findall(r"(?i)spill|lmem", t.split("== ")[0])), "binaries": {}}
for name, body, nptx in blocks:
    fns = re.findall(r"Function (\S+):\s*\n\s*REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)", body)
    out["binaries"][name] = {"ptx_entries": int(nptx), "kernels": {
        re.sub(r"^.*?_cu_[0-9a-f]+\d+", "", f[0])[:40]: {"reg": int(f[1]), "stack": int(f[2]), "shared": int(f[3]), "local": int(f[4])}
        for f in fns}}
b = out["binaries"]
out["pass"] = (len(b) == 4 and all(v["ptx_entries"] == 0 and len(v["kernels"]) >= 1 and
               all(k["local"] == 0 and k["stack"] == 0 for k in v["kernels"].values()) for v in b.values())
               and any("nest_extract_kernel" in k for k in b["nest_oracle"]["kernels"]) and out["spill_or_lmem_warnings"] == 0)
json.dump(out, open(sys.argv[2], "w"), indent=1)
print(json.dumps(out))
EOF

# ---- oracle cases (serial + hosted capsule), kept only until the checks below are done
NEST_HAR="NGRID 'NST' 15000. 2000. 30. 9000. 12000. 45 60
NESTOUT 'NST' 'nestbnd_har'
NGRID 'NS2' 8000. 9000. -20. 6000. 6000. 30 30
NESTOUT 'NS2' 'nestbnd_har2'"
run_case() {   # run_case <case> <tag> <exe> [capsule]: stage (+ har nest requests) and run in $W/<tag>
  local c="$1" tag="$2" exe="$3" cap="${4:-}" d="$W/$2" rc=0
  [[ -e "$W/$tag" ]] && { rm_run "$tag" || return 1; }
  "$PY" oracle/tools/caseman.py stage "$c" "$d" || return 1
  if [[ "$tag" == har-* ]]; then
    "$PY" - "$d/INPUT" "$NEST_HAR" <<'EOF' || return 1
import sys
p, add = sys.argv[1], sys.argv[2] + "\n"
t = open(p).read()
assert t.count("TEST 1,0\n") == 1
open(p, "w").write(t.replace("TEST 1,0\n", add + "TEST 1,0\n"))
EOF
  fi
  ( cd "$d" && if [[ -n "$cap" ]]; then export SWG_CAPSULE="$d/cap"; fi
    timeout 1200 "${RUN[@]}" "$exe" > console.log 2>&1 ) || rc=$?
  [[ $rc == 0 && -e "$d/norm_end" ]] || { echo "$tag: rc $rc"; tail -5 "$d/console.log"; return 1; }
}
do_cases() {
  mkdir -p "$W"
  local S="$ROOT/oracle/build/serial/swan.exe" H="$ROOT/build/cpu/host/swangpu"
  run_case canairy_parent can-serial "$S" || return 1
  run_case canairy_parent can-hosted "$H" cap || return 1
  run_case haringvliet01 har-serial "$S" || return 1
  run_case haringvliet01 har-hosted "$H" cap || return 1
  local f ok=0
  for f in can:nestbnd_20260320_06 can:swg_final.hot har:nestbnd_har har:nestbnd_har2 har:swg_final.hot; do
    cmp "$W/${f%%:*}-serial/${f#*:}" "$W/${f%%:*}-hosted/${f#*:}" && echo "hosted == serial: $f" || { echo "DIFF $f"; ok=1; }
  done
  local want have
  want="$("$PY" -c "import json;print([i for i in json.load(open('tests/cases/canairy_nest/case.json'))['inputs'] if i['name']=='nestbnd_20260320_06'][0]['sha256'])")"
  have="$(sha256sum "$W/can-serial/nestbnd_20260320_06" | cut -d' ' -f1)"
  echo "canairy nest file $have frozen $want"
  [[ "$want" == "$have" ]] || ok=1
  # only what the checks read is kept: capsules, hotfiles, nest files
  local t
  for t in can-serial can-hosted har-serial har-hosted; do du -sm "$W/$t"; done
  return $ok
}
step cases 2400 do_cases || exit 1

# nests: tag|capsule|hotfile|reference|xoffs|yoffs|nautical|ngrid
NESTS=(
  "can_nst|$W/can-hosted/cap.0001.swgc|$W/can-serial/swg_final.hot|$W/can-serial/nestbnd_20260320_06|-17.3|27.78|1|-16.82 27.99 0.0 0.16 0.11 314 245"
  "har_nst|$W/har-hosted/cap.0001.swgc|$W/har-serial/swg_final.hot|$W/har-serial/nestbnd_har|6960.2|0|0|15000 2000 30 9000 12000 45 60"
  "har_ns2|$W/har-hosted/cap.0001.swgc|$W/har-serial/swg_final.hot|$W/har-serial/nestbnd_har2|6960.2|0|0|8000 9000 -20 6000 6000 30 30"
)
oracle_all() {   # oracle_all <exe> <label> [--cuda]: nest_oracle on every nest -> res/oracle_<label>_<nest>.json
  local exe="$1" lab="$2" extra="${3:-}" n rc=0
  for n in "${NESTS[@]}"; do
    IFS='|' read -r tag cap hot ref xo yo na ng <<< "$n"
    "${RUN[@]}" "$exe" $extra --capsule "$cap" --hotfile "$hot" --reference "$ref" --xoffs "$xo" --yoffs "$yo" \
      --nautical "$na" --ngrid "$ng" > "$G/res/oracle_${lab}_${tag}.json" || rc=1
  done
  return $rc
}
mutants_123() {   # every mutant must fail parity on at least one nest (rc != 0 and pass false)
  local k rc=0 killed
  for k in 1 2 3; do
    oracle_all "build/cpu/nest_oracle_mut$k" "mut$k" && { echo "mutant $k SURVIVED"; rc=1; continue; }
    killed="$("$PY" -c "import json,sys;print(sum(1 for t in sys.argv[1:] if not json.load(open(t))['pass']))" "$G"/res/oracle_mut${k}_*.json)"
    echo "mutant $k killed on $killed nest(s)"
    [[ "$killed" -ge 1 ]] || rc=1
  done
  return $rc
}
step unit_cpu 600 "${RUN[@]}" build/cpu/test_nest_unit || exit 1
step unit_asan 900 "${RUN[@]}" build/cpu-asan/test_nest_unit || exit 1
step parity_cpu 900 oracle_all build/cpu/nest_oracle cpu || exit 1
step parity_asan 1800 oracle_all build/cpu-asan/nest_oracle asan || exit 1
step mutants_123 1800 mutants_123 || exit 1

# ---- serve suite configs (scratch in /dev/shm, removed by the suite)
mkcfg() {   # mkcfg <out> <bin> <backend> <scratch-tag> <r1-cuda-extras: 0|1>
  "$PY" - "$@" "$ROOT/build/cpu/swg-serve" "$W" "$ROOT/build/cuda/swg-serve_fault" <<'EOF'
import json, sys
out, binary, backend, tag, extras, refbin, w, faultbin = sys.argv[1:9]
cfg = {"bin": binary, "backend": backend, "ref_bin": refbin, "scratch": f"/dev/shm/swg-nest-gate-{tag}", "roots": [w],
       "chain": {"parent": "can", "plan": "can_nst"}, "small": "har",
       "parents": [
         {"name": "can", "capsule": f"{w}/can-hosted/cap.0001.swgc", "hotfile": f"{w}/can-serial/swg_final.hot",
          "xoffs": -17.3, "yoffs": 27.78, "nautical": True,
          "nests": [{"plan": "can_nst", "ngrid": {"xpn": -16.82, "ypn": 27.99, "alpn": 0.0, "xlenn": 0.16, "ylenn": 0.11,
                                                  "mxn": 314, "myn": 245}, "reference": f"{w}/can-serial/nestbnd_20260320_06"}]},
         {"name": "har", "capsule": f"{w}/har-hosted/cap.0001.swgc", "hotfile": f"{w}/har-serial/swg_final.hot",
          "xoffs": 6960.2, "yoffs": 0, "nautical": False,
          "nests": [{"plan": "har_nst", "ngrid": {"xpn": 15000, "ypn": 2000, "alpn": 30, "xlenn": 9000, "ylenn": 12000,
                                                  "mxn": 45, "myn": 60}, "reference": f"{w}/har-serial/nestbnd_har"},
                    {"plan": "har_ns2", "ngrid": {"xpn": 8000, "ypn": 9000, "alpn": -20, "xlenn": 6000, "ylenn": 6000,
                                                  "mxn": 30, "myn": 30}, "reference": f"{w}/har-serial/nestbnd_har2"}]}]}
if extras == "1":
    cfg["oom"] = True
    cfg["fault_bin"] = faultbin
json.dump(cfg, open(out, "w"), indent=1)
EOF
}
expect_killed4() {   # the suite must FAIL and name the isolation failure
  "${RUN[@]}" "$PY" -I tests/nest/serve_suite.py --config "$1" --out "$2" && { echo "mutant 4 SURVIVED"; return 1; }
  "$PY" -c "
import json,sys; d=json.load(open(sys.argv[1])); c={x['name']:x['ok'] for x in d['checks']}
ok = d['pass'] is False and c.get('isolation:warm_eq_cold') is False
print('mutant 4 killed: isolation:warm_eq_cold failed' if ok else 'mutant 4 not killed by the isolation check'); sys.exit(0 if ok else 1)" "$2"
}
if [[ -z "$FN" ]]; then
  mkcfg "$G/res/cfg_cpu.json" "$ROOT/build/cpu/swg-serve" cpu cpu 0
  mkcfg "$G/res/cfg_asan.json" "$ROOT/build/cpu-asan/swg-serve" cpu asan 0
  mkcfg "$G/res/cfg_cuda.json" "$ROOT/build/cuda/swg-serve" cuda cuda 1
  mkcfg "$G/res/cfg_mut4_cpu.json" "$ROOT/build/cpu/swg-serve_mut4" cpu m4c 0
  mkcfg "$G/res/cfg_mut4_cuda.json" "$ROOT/build/cuda/swg-serve_mut4" cuda m4g 0
fi
step serve_cpu 900 "${RUN[@]}" "$PY" -I tests/nest/serve_suite.py --config "$G/res/cfg_cpu.json" --out "$G/res/serve_cpu.json" || exit 1
step serve_asan 1800 "${RUN[@]}" "$PY" -I tests/nest/serve_suite.py --config "$G/res/cfg_asan.json" --out "$G/res/serve_asan.json" || exit 1
step mutant4_cpu 900 expect_killed4 "$G/res/cfg_mut4_cpu.json" "$G/res/serve_mut4_cpu.json" || exit 1

# ---- every GPU command in one locked session: unit, parity, serve (timed), mutant 4
do_gpu() {
  echo "gpu compute apps before: $(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader | tr '\n' ';')"
  nvidia-smi --query-gpu=name,driver_version,temperature.gpu,clocks.sm,clocks.mem --format=csv,noheader
  local rc=0
  "${RUN[@]}" build/cuda/test_nest_unit > "$G/logs/unit_cuda.log" 2>&1 || { echo "unit_cuda FAIL"; rc=1; }
  oracle_all build/cuda/nest_oracle cuda --cuda || { echo "parity_cuda FAIL"; rc=1; }
  "${RUN[@]}" "$PY" -I tests/nest/serve_suite.py --config "$G/res/cfg_cuda.json" --out "$G/res/serve_cuda.json" \
    > "$G/logs/serve_cuda.log" 2>&1 || { echo "serve_cuda FAIL"; rc=1; }
  expect_killed4 "$G/res/cfg_mut4_cuda.json" "$G/res/serve_mut4_cuda.json" > "$G/logs/mutant4_cuda.log" 2>&1 || { echo "mutant4_cuda FAIL"; rc=1; }
  return $rc
}
if [[ -n "$FN" ]]; then
  declare -F "$FN" > /dev/null || { echo "[gate] no function $FN" >&2; exit 2; }
  "$FN" "${FN_ARGS[@]}"; exit $?
fi
step gpu 9600 scripts/gpu_run.sh --label "$LANE" --timeout 2400 --wait 7200 -- "$ROOT/scripts/gate_m1b_nest.sh" --fn do_gpu
GPU_RC=$?

# ---- delete the regenerable runs (exact paths), then the verdict
for t in can-serial can-hosted har-serial har-hosted; do rm_run "$t"; done
rmdir -- "$W" 2>/dev/null || true
LANE_MB="$(du -sm "$OUTD" | cut -f1)"
"$PY" - "$G" "$COMMIT" "$(( $(date +%s) - T0 ))" "$LANE_MB" "$GPU_RC" <<'EOF'
import glob, json, os, sys
G, commit, wall, lane_mb, gpu_rc = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
R = lambda p: json.load(open(os.path.join(G, "res", p)))
steps = {os.path.basename(p)[:-5]: json.load(open(p)) for p in sorted(glob.glob(os.path.join(G, "steps", "*.json")))}
gate = {"lane": "m1b-canairy-serve", "commit": commit, "wall_s": wall, "steps": steps}
res = R("cuda_resources.json")
gate["build"] = {"cuda_resources": res, "pass": res["pass"] and all(steps[s]["rc"] == 0 for s in ("build_oracle", "build_cpu", "build_asan", "build_cuda"))}
par = {}
for lab in ("cpu", "asan", "cuda"):
    for f in sorted(glob.glob(os.path.join(G, "res", f"oracle_{lab}_*.json"))):
        try:
            d = json.load(open(f))
        except Exception as e:
            d = {"pass": False, "error": repr(e)}
        par[os.path.basename(f)[7:-5]] = {k: d.get(k) for k in ("pass", "mip", "hotfile_binding_exact", "cpu_census", "plan_census", "cpu_ascii_eq_oracle",
                                                                 "ascii_roundtrip_exact", "binary_roundtrip_exact", "cuda_eq_cpu",
                                                                 "cuda_ascii_eq_oracle", "cuda_extract_best_s", "cuda_device_bytes", "cpu_extract_s")}
gate["parity"] = {"runs": par, "pass": len(par) == 9 and all(v["pass"] for v in par.values())
                  and all(isinstance(v.get("cuda_eq_cpu"), dict) and len(v["cuda_eq_cpu"]) == 3 and all(v["cuda_eq_cpu"].values())
                          and v.get("cuda_ascii_eq_oracle") is True for k, v in par.items() if k.startswith("cuda"))
                  and all(v.get("cpu_ascii_eq_oracle") is True and v.get("ascii_roundtrip_exact") is True and v.get("hotfile_binding_exact") is True
                          and v.get("binary_roundtrip_exact") is True for v in par.values())}
mut = {}
for k in (1, 2, 3):
    fs = sorted(glob.glob(os.path.join(G, "res", f"oracle_mut{k}_*.json")))
    killed = []
    for f in fs:
        try:
            if not json.load(open(f))["pass"]:
                killed.append(os.path.basename(f)[12:-5])
        except Exception:
            killed.append(os.path.basename(f)[12:-5] + "(crash)")
    mut[f"mut{k}"] = {"killed_on": killed, "killed": len(killed) >= 1}
for b in ("cpu", "cuda"):
    try:
        d = R(f"serve_mut4_{b}.json")
        c = {x["name"]: x["ok"] for x in d["checks"]}
        mut[f"mut4_{b}"] = {"killed": d["pass"] is False and c.get("isolation:warm_eq_cold") is False,
                            "failed_checks": [n for n, ok in c.items() if not ok]}
    except Exception as e:
        mut[f"mut4_{b}"] = {"killed": False, "error": repr(e)}
gate["mutants"] = {"detail": mut, "killed": sum(1 for v in mut.values() if v["killed"]), "total": len(mut)}
gate["mutants"]["pass"] = gate["mutants"]["killed"] == gate["mutants"]["total"] == 5
units = {}
for lab in ("cpu", "asan", "cuda"):
    log = os.path.join(G, "logs", f"unit_{lab}.log")
    t = open(log).read() if os.path.exists(log) else ""
    units[lab] = t.strip().splitlines()[-1] if t.strip() else "missing"
    if lab == "cuda" and "cuda: skipped" in t:
        units[lab] = "CUDA tests skipped: " + units[lab]
gate["unit"] = {"summary": units, "pass": all(steps.get(f"unit_{x}", {}).get("rc") == 0 for x in ("cpu", "asan")) and
                units["cuda"].startswith("test_nest_unit:") and units["cuda"].endswith(" 0 failed")}
serve = {}
for lab in ("cpu", "asan", "cuda"):
    try:
        d = R(f"serve_{lab}.json")
        serve[lab] = {"pass": d["pass"], "n_checks": d["n_checks"], "n_fail": d["n_fail"], "negatives": d.get("negatives"),
                      "twelve_pair_extract_handoff_us": d.get("twelve_pair_extract_handoff_us"),
                      "chain_resident_timing": d.get("chain_resident_timing"), "chain_digest_timing": d.get("chain_digest_timing"),
                      "setup_s": d.get("setup_s"), "stats": d.get("stats"), "hello": d.get("hello"),
                      "r1": {"checks": sum(1 for c in d["checks"] if c["name"].startswith("r1:")),
                             "failed": [c["name"] for c in d["checks"] if c["name"].startswith("r1:") and not c["ok"]],
                             "oom": d.get("r1_oom"), "fault": d.get("r1_fault")}}
    except Exception as e:
        serve[lab] = {"pass": False, "error": repr(e)}
# r1 closures: every backend runs them (hotfile binding, confinement, re-ingest); cuda adds the real OOM and the
# injected-fault sweep (>= 3 sites each for load_parent / plan / ingest)
def r1_ok(lab, v):
    r = v.get("r1") or {}
    if not r or r.get("failed") or r.get("checks", 0) < 28:
        return False
    if lab != "cuda":
        return True
    f = r.get("fault") or {}
    return (r.get("oom") or {}).get("load_parent") is not None and all((f.get(op) or {}).get("sites", 0) >= 3 and not f[op]["bad"]
                                                                       for op in ("load_parent", "plan", "ingest"))
gate["serve"] = {"runs": serve, "pass": all(v["pass"] and (v.get("negatives") or {}).get("refused", 0) >= 60 and r1_ok(k, v)
                                            for k, v in serve.items())}
gate["disk"] = {"lane_dir_mb": lane_mb, "pass": lane_mb <= 50}
gate["gpu_rc"] = gpu_rc
parts = ("build", "parity", "mutants", "unit", "serve", "disk")
gate["verdict"] = "PASS" if all(gate[p]["pass"] for p in parts) and gpu_rc == 0 else "FAIL"
gate["failed_parts"] = [p for p in parts if not gate[p]["pass"]]
json.dump(gate, open(os.path.join(G, "gate.json"), "w"), indent=1)
print(json.dumps({"verdict": gate["verdict"], "failed": gate["failed_parts"], "mutants": f"{gate['mutants']['killed']}/{gate['mutants']['total']}",
                  "wall_s": wall, "lane_mb": lane_mb}))
sys.exit(0 if gate["verdict"] == "PASS" else 1)
EOF
