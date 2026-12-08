# V4-PROD GPU candidate chain (lane m1b-v4-prod-gpu; L0163 + L0210).  Sourced by scripts/gate_v4_prod.sh --mode gpu AFTER its
# CPU chain was scored (W/gate.json); uses the gate's W R C0 C1 PY EXE STRICT_EXE BATCH_TOOL COMMIT DIRTY ROOT DECKS ANCH T0.
# Everything lives in G = W/gpu (receipts G/receipts/<step>.json via tests/v4_prod/v4_gpu.py; a step is skipped only on a
# verified receipt; a run is reused only through its all-file seal).  Every GPU command: scripts/gpu_run.sh --label
# m1b-v4-prod-gpu, logged twice (outer line by this shell, inner wall-clock line inside the lock by gpu_cmd) -> v4_gpu.py score.
G="$W/gpu"; GR="$G/runs"; GLOG="$G/gpu_cmds.tsv"; GOUT="$G/gpu_cmds_outer.tsv"
mkdir -p "$G/receipts" "$G/logs" "$GR" "$G/l1" "$G/l2" "$G/l3" "$G/attest" "$G/rot"
rm -f -- "$G/gate.json"
GV=( "$PY" -W ignore tests/v4_prod/v4_gpu.py )
GPU_ENV=( env SWG_BACKEND=cuda SWG_FALLBACK=none SWG_ADMIT=implemented )

gpurun() {  # gpurun <label> <timeout_s> <cmd...>: one GPU command under the machine-wide lock (queue wait up to 2 h)
  local lab="$1" tmo="$2"; shift 2; local rc=0
  [[ -e "$SWG_DATA/PAUSE" ]] && { echo "[gate-v4-gpu] PAUSED"; exit 3; }
  printf "%s\t%s\n" "$lab" "$(date +%s)" >> "$GOUT"
  "$ROOT/scripts/gpu_run.sh" --label "${SWG_GPU_LABEL:-m1b-v4-prod-gpu}" --timeout "$tmo" --wait 7200 -- \
    bash -c 't0=$(date +%s.%N); rc=0; "${@:3}" || rc=$?; printf "%s\t%s\t%s\t%s\n" "$2" "$t0" "$(date +%s.%N)" "$rc" >> "$1"; exit $rc' \
    _ "$GLOG" "$lab" "$@" || rc=$?
  return $rc
}

gstep() {  # gstep <name> <fn>
  local n="$1"; shift
  if "${GV[@]}" receipt-verify --work "$W" --step "$n" --commit "$COMMIT" --exe "$EXE" > "$G/logs/$n.receipt" 2>&1; then
    echo "[gate-v4-gpu] $n: receipt verified (resume)"; return 0; fi
  [[ -e "$SWG_DATA/PAUSE" ]] && { echo "[gate-v4-gpu] PAUSED"; exit 3; }
  rm -f -- "$G/receipts/$n.json"
  local t=$(date +%s) rc=0
  "$@" > "$G/logs/$n.log" 2>&1 || rc=$?
  if [[ $rc == 0 ]]; then "${GV[@]}" receipt-write --work "$W" --step "$n" --commit "$COMMIT" --exe "$EXE" >> "$G/logs/$n.receipt" 2>&1 || rc=98; fi
  touch "$G/steps.tsv"; awk -F'\t' -v n="$n" '$1 != n' "$G/steps.tsv" > "$G/steps.tsv.tmp"
  printf "%s\t%s\t%s\n" "$n" "$rc" "$(( $(date +%s) - t ))" >> "$G/steps.tsv.tmp"; mv -f -- "$G/steps.tsv.tmp" "$G/steps.tsv"
  echo "[gate-v4-gpu] $n: rc=$rc ($(( $(date +%s) - t )) s)"
  return 0
}

grun() {  # grun <case> <dir> [ENV=.. ...]: one hosted GPU prod run through run_anchor.sh (fresh dir, sealed on success)
  local c="$1" d="$2"; shift 2
  runok "$d" && return 0
  rm -rf -- "$d"; rm -f -- "$d.seal.json"
  local rc=0
  gpurun "run:$(basename "$d")" 1800 env "$@" V4_EXE="$EXE" V4_STRIP_BLOCK=0 SWG_CPUS="$C1" "${GPU_ENV[@]:1}" \
    tests/v4_prod/run_anchor.sh "$c" gpu "$d" > "$d.log" 2>&1 || rc=1
  runseal "$d" >> "$d.log" 2>&1 || true
  if ! runok "$d"; then
    # a deck refused by the feature gate is a recorded outcome (never a PASS): run.json + swg_run.jsonl stay, the deck is
    # judged NOT-ADMITTED and scored as an explicit [U] row; any other failure (crash, attestation, non-finite) fails the step
    # r1 (Neon Pass-1 A2): verified from swg_run.jsonl (strict JSON, every dispatch cleanly refused) + bound to the attested
    # prod host, never from the run.json status string alone
    if "${GV[@]}" verify-not-admitted --run "$d" --attest "$G/attest/attest.json" --commit "$COMMIT" >> "$d.log" 2>&1; then
      find "$d" -maxdepth 1 -type f ! -name run.json ! -name swg_run.jsonl ! -name console.log -delete
      echo "[gate-v4-gpu] run $d NOT ADMITTED (recorded)"; return 0
    fi
    echo "[gate-v4-gpu] run $d failed: $(tail -2 "$d.log" | tr '\n' ' ')"; return 1
  fi
  return $rc
}
judged() {  # judged <run dir> <out doc> <cmd...>: NOT-ADMITTED stub for a refused deck, else the judge command
  local d="$1" o="$2"; shift 2
  rm -f -- "$o"
  if [[ -f "$d/run.json" && ! -f "$d/swg_final.hot" ]] && "${GV[@]}" verify-not-admitted --run "$d" --attest "$G/attest/attest.json" --commit "$COMMIT" > /dev/null 2>&1; then
    "${GV[@]}" not-admitted --run "$d" --out "$o"; return 0
  fi
  "$@" --out "$o" || true
}

grot() {  # grot <plan line> (v4_rot.py plan --variant gpu): one GPU rotation run (lane m1b-f1-v4-ratify), sealed on success;
  #   a run whose device solve the counted unfixtured-arm guard abandoned is a recorded FAIL-CLOSED outcome (explicit [U], never
  #   PASS), verified from swg_run.jsonl + the attested prod host; any other failure fails the step
  local n c deck dsha fi np st; read -r n c deck dsha fi np st <<< "$1"
  local d="$GR/$n"
  runok "$d" && return 0
  rm -rf -- "$d"; rm -f -- "$d.seal.json"
  local ev=( V4_EXE="$EXE" V4_STRIP_BLOCK=0 SWG_CPUS="$C1" "${GPU_ENV[@]:1}" )
  [[ "$deck" != - ]] && ev+=( V4_DECK="$ROOT/$deck" V4_DECK_SHA256="$dsha" )
  [[ "$fi" != 0 ]] && ev+=( V4_FORCE_REPLACE_NUM=1 V4_FORCE_ITERS="$fi" V4_FORCE_NPNTS="$np" V4_FORCE_STOPC="${st//_/ }" )
  gpurun "run:$n" 1800 env "${ev[@]}" tests/v4_prod/run_anchor.sh "$c" gpu "$d" > "$d.log" 2>&1 || true
  runseal "$d" >> "$d.log" 2>&1 || true
  runok "$d" && return 0
  if "${GV[@]}" verify-fail-closed --run "$d" --attest "$G/attest/attest.json" --commit "$COMMIT" >> "$d.log" 2>&1; then
    find "$d" -maxdepth 1 -type f ! -name run.json ! -name swg_run.jsonl ! -name console.log -delete
    echo "[gate-v4-gpu] run $d FAIL-CLOSED (unfixtured-arm guard; recorded)"; return 0
  fi
  echo "[gate-v4-gpu] rotation run $d failed: $(tail -2 "$d.log" | tr '\n' ' ')"; return 1
}

do_gpu_attest() {
  local d="$G/attest/strict_live" lrc=0
  rm -rf -- "$d"
  # fail-first negative control: the STRICT hosted binary on the GPU under the prod expectation must be refused per run
  gpurun "neg:strict_live" 900 env V4_EXE="$STRICT_EXE" V4_STRIP_BLOCK=0 SWG_CPUS="$C1" "${GPU_ENV[@]:1}" \
    tests/v4_prod/run_anchor.sh haringvliet01 gpu "$d" > "$G/attest/strict_live.log" 2>&1 || lrc=$?
  find "$d" -maxdepth 1 -type f ! -name run.json ! -name swg_run.jsonl ! -name console.log ! -name norm_end -delete 2>/dev/null || true
  "${GV[@]}" attest-step --exe "$EXE" --strict-exe "$STRICT_EXE" --live-run "$d" --live-rc "$lrc" --out "$G/attest/attest.json"
}

do_gpu_runs() {
  local rc=0
  # serial32 twin of the 100-iteration stress run (CPU, core C0) in parallel with the GPU queue (core C1)
  ( runok "$GR/haringvliet01-serial-forced100" || { rm -rf -- "$GR/haringvliet01-serial-forced100"; SWG_CPUS=$C0 V4_STRIP_BLOCK=0 V4_FORCE_ITERS=100 V4_FORCE_NPNTS=101. \
      V4_FORCE_STOPC="0.005 0.01 0.005" tests/v4_prod/run_anchor.sh haringvliet01 serial "$GR/haringvliet01-serial-forced100" \
      > "$GR/haringvliet01-serial-forced100.log" 2>&1; runseal "$GR/haringvliet01-serial-forced100" >> "$GR/haringvliet01-serial-forced100.log" 2>&1; }
    runok "$GR/haringvliet01-serial-forced100" ) & local ps=$!
  for c in $DECKS; do grun "$c" "$GR/$c-gpu" || rc=1; done
  grun haringvliet01 "$GR/haringvliet01-gpu-forced" V4_FORCE_ITERS=18 V4_FORCE_STOPC="0.005 0.01 0.005" || rc=1
  grun canairy_nest "$GR/canairy_nest-gpuchain" V4_NESTBND="$GR/canairy_parent-gpu/nestbnd_20260320_06" || rc=1   # GPU parent -> GPU nest
  grun haringvliet01 "$GR/haringvliet01-gpu-forced100" V4_FORCE_ITERS=100 V4_FORCE_NPNTS=101. V4_FORCE_STOPC="0.005 0.01 0.005" || rc=1
  local jr; jr=$("$PY" tests/v4_prod/v4_rot.py plan --variant gpu) || rc=1        # lane m1b-f1-v4-ratify: rotation decks
  while read -r ln; do grot "$ln" || rc=1; done <<< "$jr"
  wait $ps || { rc=1; echo "[gate-v4-gpu] serial forced100 failed"; }
  return $rc
}

do_gpu_scene() {
  local S="$G/scene"
  rm -rf -- "$S"; mkdir -p "$S/cold"
  ln -s "$W/scene/serial" "$S/serial"; ln -s "$W/scene/ref64" "$S/ref64"; ln -s "$W/scene/cold/serial" "$S/cold/serial"
  gpurun "scene:frozen" 3600 env V4_EXE="$EXE" SWG_CPUS="$C1" "$PY" tests/v4_prod/v4_scene.py run --variant gpu --work "$S" || return 1
  rm -f -- "$G/scene.json"
  "$PY" -W ignore tests/v4_prod/v4_scene.py measure --work "$S" --out "$G/scene.json" --cand gpu --depth-run "$R/m1b_roi_surfspot_a-serial" || return 1
  local ks; ks=$("$PY" tests/v4_prod/v4_scene.py select --scene "$G/scene.json" --cand gpu)
  gpurun "scene:cold" 3600 env V4_EXE="$EXE" SWG_CPUS="$C1" "$PY" tests/v4_prod/v4_scene.py run --variant gpu --work "$S" --keys "$ks" --cold || return 1
  rm -f -- "$G/scene.json"
  "$PY" -W ignore tests/v4_prod/v4_scene.py measure --work "$S" --out "$G/scene.json" --cand serial --depth-run "$R/m1b_roi_surfspot_a-serial"
}

do_gpu_judge() {
  local rc=0
  for a in $ANCH; do id=${a%%:*}; c=${a#*:}
    judged "$GR/$c-gpu" "$G/l1/$id.gpu.json" "$PY" -W ignore tests/v4_prod/v4_judge.py layer1 --bands "$W/v4_bands.json" --cache "$W/cache" \
      --anchor "$id" --cand "$GR/$c-gpu"
    [[ -f "$G/l1/$id.gpu.json" ]] || rc=1
  done
  judged "$GR/canairy_nest-gpuchain" "$G/l1/A4_spherical_nest.gpuchain.json" "$PY" -W ignore tests/v4_prod/v4_judge.py layer1 \
    --bands "$W/v4_bands.json" --cache "$W/cache" --anchor A4_spherical_nest --cand "$GR/canairy_nest-gpuchain"
  [[ -f "$G/l1/A4_spherical_nest.gpuchain.json" ]] || rc=1
  for c in $DECKS; do
    judged "$GR/$c-gpu" "$G/l2/$c.gpu.json" "$PY" -W ignore tests/v4_prod/v4_judge.py layer2 --serial "$R/$c-serial" --cand "$GR/$c-gpu" --case "$c"
    [[ -f "$G/l2/$c.gpu.json" ]] || rc=1
  done
  "$PY" -W ignore tests/v4_prod/v4_judge.py layer2 --serial "$R/haringvliet01-serial-forced" --cand "$GR/haringvliet01-gpu-forced" \
    --case haringvliet01 --forced 18 --no-f1 --out "$G/l2/forced_haringvliet01.gpu.json" || true
  [[ -f "$G/l2/forced_haringvliet01.gpu.json" ]] || rc=1
  "$PY" -W ignore tests/v4_prod/v4_judge.py layer3 --scene "$G/scene.json" --cand-variant gpu --out "$G/l3/gpu.json" || true
  [[ -f "$G/l3/gpu.json" ]] || rc=1
  rm -f -- "$G/rot/gpu.json"                                      # lane m1b-f1-v4-ratify: rotation document of the GPU candidate
  "$PY" -W ignore tests/v4_prod/v4_rot.py judge --runs "$GR" --variant gpu --serial-runs "$R" --out "$G/rot/gpu.json" || true
  [[ -f "$G/rot/gpu.json" ]] || rc=1
  return $rc
}

do_gpu_batch() {
  local B="$G/batch" cr="$G/batch/cap_run"
  rm -rf -- "$B"; mkdir -p "$B/cap"
  "$PY" oracle/tools/caseman.py stage m1b_surf "$cr" > /dev/null
  # dispatch-entry capsule of the base deck (hosted front end, SWG_BACKEND=cpu: no GPU command)
  ( cd "$cr" && SWG_BACKEND=cpu SWG_CAPSULE="$B/cap/m1b_surf" SWG_CAPSULE_MAX=1 timeout 900 nice -n 19 taskset -c "$C0" "$STRICT_EXE" > console.log 2>&1 ) || return 1
  [[ -s "$B/cap/m1b_surf.0001.swgc" ]] || return 1
  cp -- "$cr/m1b_surf.bot" "$B/m1b_surf.bot"; rm -rf -- "$cr"
  "${GV[@]}" batch-plans --bot "$B/m1b_surf.bot" --hot "$R/m1b_surf-serial/swg_final.hot" --outdir "$B" || return 1
  gpurun "batch:b1_b64_b65" 1800 bash -c 'for b in 1 64 65; do nice -n 19 taskset -c "$2" "$1" --capsule "$3/cap/m1b_surf.0001.swgc" \
      --plan "$3/plan_b$b.json" --out "$3/result_b$b.json" --backend cuda --capacity $b --groups 1 > "$3/tool_b$b.log" 2>&1 || exit 1; done' \
    _ "$BATCH_TOOL" "$C1" "$B"
}

do_layer4() {
  "${GV[@]}" stress --gpu "$GR/haringvliet01-gpu-forced100" --serial "$GR/haringvliet01-serial-forced100" --gpu-free "$GR/haringvliet01-gpu" \
    --serial-free "$R/haringvliet01-serial" \
    --out "$G/l4_stress.json" || return 1
  "${GV[@]}" batch-score --outdir "$G/batch" --out "$G/l4_batch.json" || return 1
  "${GV[@]}" layer4 --stress "$G/l4_stress.json" --batch "$G/l4_batch.json" --out "$G/layer4.json"
}

gpu_chain() {
  echo "[gate-v4-gpu] exe=$EXE strict=$STRICT_EXE batch_tool=$BATCH_TOOL work=$G"
  gstep gpu_attest do_gpu_attest
  gstep gpu_runs do_gpu_runs
  gstep gpu_scene do_gpu_scene
  gstep gpu_judge do_gpu_judge
  gstep gpu_batch do_gpu_batch
  gstep layer4 do_layer4
  "${GV[@]}" report --work "$W" --out "$G/layer1_table.md" || true
  local n_out=0; [[ -f "$GOUT" ]] && n_out=$(wc -l < "$GOUT")
  "${GV[@]}" score --work "$W" --commit "$COMMIT" --exe "$EXE" --strict-exe "$STRICT_EXE" --dirty "$DIRTY" --gpu-log "$GLOG" \
    --gpu-outer "$GOUT" --wall $(( $(date +%s) - T0 )) --out "$G/gate.json"
}

gpu_hygiene() {   # exact paths: bulk GPU runs, scene runs, batch capsule / ROI files; the evidence JSONs stay
  rm -rf -- "$GR" "$G/scene" "$G/batch/cap"
  rm -f -- "$G"/batch/*.f32
}
