# AI Agent Guide (`llms.txt`)

This page is a structured, unambiguous operating reference written specifically for **AI coding agents, workflow orchestrators, and scientific optimization agents** interacting with `swan_gpu`.

- **Compact Discovery Index:** [`https://science-to-gpu.github.io/swan_gpu/llms.txt`](llms.txt)
- **Single-File Full Digest:** [`https://science-to-gpu.github.io/swan_gpu/llms-full.txt`](llms-full.txt)
- **Machine-Readable Benchmarks JSON:** [`https://science-to-gpu.github.io/swan_gpu/data/benchmarks.json`](data/benchmarks.json)
- **Exact 4-Wave (WRT/XNL) Evidence JSON:** [`https://science-to-gpu.github.io/swan_gpu/data/xnl_crown.json`](data/xnl_crown.json)

---

## Scaling & Batch Planning (rules for AI agents)

- GPU speedup is a function of **parallel work per launch**: `grid points per case × cases per batch`. A single small run
  (`B=1`, `~5k` points) reaches `23.3×` vs serial on a GTX 1080 Ti `[M]`; the same deck as a batch of `B=396` reaches
  `96.5×` aggregate throughput `[M]`. On an RTX 5090: `48.6×` at `B=1`, `1,079.2×` batched throughput at `B=1024` `[M]`
  (`0` CRC mismatches across `4,100` CRC-verified copies out of `9,107` timed batched solves; receipts `b6e8837d8919…`, `c1d7728265d7…`).
- **Plan batches, not runs:** group all variants that share one computational grid (forcing, boundaries, water level,
  bathymetry, friction, hours of a forecast) into one `swg-serve` / `FullPhysEngine` batch; never launch one CLI process per variant.
- **Size B from VRAM:** run `B=1` and `B=2`, take the per-case slope, fill to `~85 %` of the card. Measured slope here:
  `≈ 24.5 MiB/case` (`B=396` → `88 %` of 11 GiB; `B=1146` → `83 %` of 32 GB).
- **Throughput saturates** once SMs are full (GTX 1080 Ti: near `B=128`); beyond that, larger B only adds VRAM use. On cards
  with more SMs the knee moves to larger B: RTX 5090 (170 vs 28 SMs) keeps gaining up to `B=512`–`1024` `[M]`.
- **Quote hero numbers only from `data/benchmarks.json` `hero_vram` cards** (both `measured` `[M]`), each with its card and
  its own-host serial reference; never mix a card's speedup with another host's serial wall.
- Speedup definition used everywhere in the hero data: `serial wall (1 core, full run) / (GPU solve wall / B)`.

## `v3.1.0` Option Accounting (quote exactly)

**`v3.1.0` option accounting — all `128` discrete values of the `36` SWAN 41.51 numerical switches, `0` gaps:** `59` gpu-validated + `62` gpu-implemented + `7` host-io = `128`.
- **`59` gpu-validated** (`46` explicit `features.yaml` rows + `11` gated-off defaults + `2` implied): run on the GPU in *release* builds, critic-reviewed, `0` bit differences vs serial SWAN 41.51 (`strict` FP: natively measured `[M]` on both `sm_61` and `sm_120` across all `59/59` values).
- **`62` gpu-implemented**: ported and bit-exact in validation, admitted on the GPU only by *validation* builds (`SWG_ADMIT=implemented`); release builds run these options on SWAN 41.51's embedded Fortran solver (fail-closed, never approximated).
- **`7` host-io** (`NSTATC=-1`, `ICOND=0..3`, `BNAUT=0/1`): handled by SWAN's own Fortran front end before/after the solve.
- `gpu-implemented` is **not** `gpu-validated`: never quote `128` as "GPU-validated". See [Release Policy §3](release-policy.md#3-mandatory-validation-gates-before-any-tag) for the native `sm_61` + `sm_120` `[M]` proof across all `59/59` values (`ea4f9f6`, `29/29` decks, `118/118` cross-host files, `15/15` sanitizers `0/0/0`, `4/4` CUDA 13.1 DSOs `0` spills / `0` PTX).

## 1. Decision Tree — Which Entry Point Should I Call?

| User / Task Goal | Use This Entry Point (Stability Tier) | Why |
|---|---|---|
| Run a single standard SWAN 41.51 `INPUT` directory | `build/cuda/host/swangpu` *(public `v2.x` / `v3.x` stable contract)* | Drop-in replacement for `swan.exe`; reads `INPUT`, writes `.mat`/`.tab`/`.spc`/`.hot`/`PRINT` + `swg_run.jsonl` (additive-only schema introduced in `v2.x`, continuing unchanged across `v3.x`, pinned by `tests/contracts/test_v2_contracts.py`). |
| `.swn` directory sweeps, manifests & wave-energy matrices (e.g., `swan-agent`) | `tools/swg-batch {swanrun,run,compare,selftest}` *(recommended public batch CLI, `55/55` unit tests)* | Stages `<casename>.swn → INPUT`, auto-batches compatible stationary cases through persistent `swg-serve` (`--mode auto\|serve`, `.mat` outputs) or bounded `swangpu` workers (`--mode cli`, all SWAN outputs), forwards `SWG_BACKEND` consistently to `swangpu` + `swg-serve`, and supports `--resume` & bitwise `compare`. |
| Guarantee GPU execution (never silently fall back to CPU) | `SWG_FALLBACK=none swangpu` *(public `v2.x` / `v3.x` stable contract)* | Fails closed with status `-4` + exact refusal reason if any option is not `gpu-validated`. |
| Persistent single-grid multi-sea-state / multi-hour daemon | `build/cuda/swg-serve --backend cuda --allow-root <DIR>` *(public `v2.x` / `v3.x` stable `swg-serve/1` NDJSON)* | Persistent warm CUDA context, `load_stage21`/`run_stage21` v4 heterogeneous `G=B` batching (`heterogeneous_wlev: true`, `max_tile: "auto"`, SMEM `dsxs_fast` `DISSURF`, optional GPU `SPECOUT SPEC2D ABS\|REL`) and `load_p4`/`run_p4` `parent → nest` (`11.05 s` for `12×` pairs). |
| In-memory inverse seabed / friction optimization across `B=64..100+` variants | `swg::batch::FullPhysEngine` (`src/batch/batch_fullphys.h`) or `python/swg_batch` *(operational / internal API)* | Resident `G ≥ 1` groups, `update_bathymetry()` / `update_friction()`, `ICOND=4` warm starts, VRAM tiling, direct VRAM ROI (`SwgRoiQty` / DLPack, 0 disk I/O), and operational coastal hourly helpers. Prefer `tools/swg-batch` or `swg-serve/1` for pinned `v2.x` / `v3.x` external integration contracts. |
| Exact reverse-mode gradients (`loss.backward()`) for bathymetry / parameter inversion | `libswg_adjoint.so` (`src/adjoint/abi/adj_capi.h`, `SWG_ADJ_ABI_VERSION=1`) or `from swg_batch import AdjointEngine` *(upgraded in `v3.1.0`)* | Exact reverse-mode adjoint sensitivities (`depth`, `wlev`, `cf`, `psurf`, uniform & spatial `VARWI` `wind`, `bc_spec`, `initial_ac2`, incl. `LTA`/`DCTA` triads, from 9 ROI observables + `AC2`) with `0` forward cubin diffs (`mode="discrete"` or `"dia_implicit"` with `r=0.50` selective shift, persistent `SwgAdjEngine`, no auto fallback; `ift`/`IQUAD=51–53`/`prod`/argmax refused fail-closed). See [Differentiable SWAN](differentiable-swan.md). |
| Reproducible containerized deployment | `podman build -f docker/Dockerfile --build-arg SWG_CUDA_ARCH=<arch>` *(recipe verified `[M]` by rootless Podman `sm_61` build + CPU-only smoke; Docker engine & in-container GPU `[U]`)* | Multi-stage CUDA image packaging release + validation binaries, pristine serial oracle, `tools/`, and `BUILD_INFO.json` (no untested prebuilt fatbins published). |
| Verify GPU output against official SWAN 41.51 | `PYTHONPATH=tools python3 -m swgcmp compare <ref> <cand> --mode strict --out cmp.json` | Machine-readable JSON verdict (`verdict == "PASS"`, `fields_failed == 0`, exit code `0`). |
| Replay or localize a divergence without Fortran | `build/cuda/swg-replay` on capsule captured with `SWG_CAPSULE=<prefix>` | Isolates divergence to exact `(sweep, task, phase, bin)`. |

---

## 2. Exact Binaries, Flags & Exit Codes

### `swangpu` (Drop-In Hosted SWAN 41.51)

- **Invocation:** Run inside a case directory containing `INPUT`:
  ```bash
  SWG_FALLBACK=none SWG_RUN_RECORD=swg_run.jsonl /path/to/swangpu
  ```
- **Stability contract (`v2.x` / `v3.x`, additive-only):** `swg_run.jsonl` (pinned keys: `advance_status` `0`/`1`/`-4`, `gpu_admitted`, `backend`, `reason`, `error`, `binary`, `admission`, `fp_profile`, `solve`, `gate_rows`, `blockers`) and `swg-serve/1` NDJSON replies/errors (introduced in `v2.x`, continuing unchanged across `v3.x`) are contract-tested by `python3 -I -B -W error tests/contracts/test_v2_contracts.py --selftest` (`1059/1059` probes) and `--live` (CPU + CUDA). New keys may be added in `v2.x` / `v3.x`; pinned keys are never removed, renamed, or retyped.
- **Success check (MUST check ALL 3):**
  1. Process exit code is `0`
  2. File `norm_end` exists in the run directory (SWAN's normal-termination marker)
  3. `swg_run.jsonl` dispatch record has `advance_status == 0`, `error == null`, and `backend == "cuda"` (if GPU was required)
- **ABI status codes (`src/abi/swg.h`, logged as `advance_status` in `swg_run.jsonl`):**
  - `0` (`SWG_OK`): Solved by `libswg` (`cuda` or `cpu`).
  - `1` (`SWG_CPU_PATH`): Selects embedded SWAN 41.51 Fortran fallback (`SWG_FALLBACK=cpu`; verify run completion from expected outputs & termination diagnostics).
  - `-1` (`SWG_ERR_ARG`): Invalid argument or missing host array.
  - `-2` (`SWG_ERR_STATE`): Invalid handle/spec lifecycle state.
  - `-3` (`SWG_ERR_IO`): Capsule or file I/O error.
  - `-4` (`SWG_ERR_NO_FALLBACK`): Fail-closed refusal or run-time abandonment under `SWG_FALLBACK=none` (no solver completed this dispatch, no Fortran fallback ran, no scored wave outputs; a device attempt may have occurred before abandonment; ignore `"backend": "fortran"`).
  - `-5` (`SWG_ERR_ADMISSION`): Admission or resource check failed.
  - `-6` (`SWG_ERR_FORMAT`): Malformed capsule/format.
  - `-7` (`SWG_ERR_INTERNAL`): Internal solver error.
  - `-8` (`SWG_ERR_BUSY`): Another live handle already owns a device solve in this process.

### `swg-serve` (Persistent Operational Server)

- **CLI:** `swg-serve [--backend auto|cuda|cpu] [--allow-root DIR]...`
- **Exit codes:** `0` clean shutdown, `1` init error (prints `{"id":null,"ok":false,"error":"..."}` on stdout), `2` invalid CLI args.
- **Reply invariant:** Every response line on `stdout` is one JSON object with `"ok": true|false` and `"us"` (latency in microseconds). If `"ok": false`, `"error"` holds the exact failure reason and server state is unchanged.
- **`v2.1.0+` `swg-serve` v4 batching (`load_stage21` / `run_stage21` / `unload_stage21`):**
  - Pass `"heterogeneous_wlev": true` (requires a fast-rebind-eligible template, `"fast_rebind": true`), `"max_tile": "auto"` (`B <= 64`, auto-sized to free VRAM and pinned host staging; explicit `"max_pin_bytes"` accepts `1` byte through `128 GiB`, omit for dynamic `/proc/meminfo` default), `"streams": 1`, `"executor": "graph"`, and `"prep_threads": 0` (auto affinity) to `load_stage21` (`0` CUDA graph rebuilds, `0` solve-loop device allocations; eligible `DISSURF` decks automatically run inside the SMEM-resident `dsxs_fast` kernel).
  - In `run_stage21`, per-hour `"wind"` is **mandatory** when `IWIND != 0` and **forbidden** when `IWIND == 0` (`VARWI` selects gridded/file wind vs uniform `{"u10", "wdic"}`; `"format": "inpgrid"` requires `VARWI` and `"wind_inpgrid": true` on `load_stage21`).
  - With `"max_tile": "auto"`, run distinct basins **sequentially**: `load_stage21` → `run_stage21` (up to `max_hours` = `1024` hours per call; split longer forecasts into chunks `<= 1024` hours) → `unload_stage21`.
  - For arbitrary-point 2-D spectral ASCII output, pass `"specout": {"points_file"|"xy": ..., "freq_kind": "abs"|"rel"}` to `load_stage21` and `"specout_out"` per hour in `run_stage21` (`VaDens`, `INRHOG=0`, `OFAC=1`; `0` byte diffs vs serial SWAN 41.51; `INRHOG=1`/`EnDens` and `wet_mask + specout_out` are refused fail-closed). See [Inverse & Nesting (`swg-serve` v4)](inverse-and-nesting.md#swg-serve-v4-heterogeneous-batching).

### `swg-replay` (Capsule Replay & Phase Diff)

- **CLI:**
  ```bash
  swg-replay --batch <cap.swgc> [--backend cpu|cuda] [--executor levels|graph|coop|queue] \
             [--mapping cta|warp|hybrid] [--batch B] [--json out.json]
  swg-replay --dump-phases <cap.swgc> --out <snap.spl> [--backend cpu|cuda]
  swg-replay --diff-phases <snapA.spl> <snapB.spl> [--json diff.json]
  ```
- **Exit codes:** `0` success / identical, `1` verification or diff failed, `2` usage / I/O error.

### `tools/swg-batch` (Drop-In `swanrun` & Multi-Sea-State Batch CLI)

- **CLI (`v2.3.0`, pure Python 3 stdlib):**
  ```bash
  tools/swg-batch swanrun -input <casename> [--swangpu EXE] [--fallback cpu|none] [--json-receipt PATH]
  tools/swg-batch run (--cases-dir D | --cases-glob G | --manifest F | --template T --matrix M) \
    --out-dir OUT [--mode auto|serve|cli] [--jobs N] [--backend cuda|cpu] [--resume] [--dry-run]
  tools/swg-batch compare <ref_dir> <test_dir> [--files ...] [--allow-ref-extra-vars] [--json report.json]
  tools/swg-batch selftest
  ```
- **Output & backend contract:** `--mode cli` produces all SWAN deck outputs (`.mat`, `.tab`, `.spc`, `.hot`, `PRINT`); `--mode serve` (and served groups in `auto`) emits `swg-serve` `BLOCK` `.mat` outputs only. Both `--backend` and `SWG_BACKEND` env propagate identically to `swangpu`, `swg-serve --backend`, and resume receipts.

### `swgcmp` (Oracle Parity Comparator)

- **CLI:**
  ```bash
  PYTHONPATH=tools python3 -m swgcmp compare <ref_dir_or_file> <cand_dir_or_file> \
    --mode strict --out cmp.json
  ```
- **Exit codes:** `0` PASS, `1` FAIL. Always inspect `verdict`, `fields_compared`, `fields_identical`, `fields_failed`, `nonfinite`, `missing_in_candidate`, and `extra_in_candidate` in `cmp.json`.

---

## 3. Environment Variables Quick Table

| Variable | Scope | Values (Default) | Effect |
|---|---|---|---|
| `SWG_FALLBACK` | Release + Val | `cpu` \| `none` (`cpu`) | Fortran fallback vs fail-closed abort (`status -4`). |
| `SWG_RUN_RECORD` | Release + Val | `<path>` \| `none` \| `off` (`swg_run.jsonl`) | Path to JSON-Lines dispatch record. |
| `SWG_CAPSULE` | Release + Val | `<prefix>` *(unset)* | Dump verified `.swgc` capsule(s) at dispatch entry. |
| `SWG_CAPSULE_MAX` | Release + Val | int (`1`) | Max capsules dumped per process. |
| `SWG_FAIL_CAPSULE` | Release + Val | `<path>` *(unset)* | Dump capsule on admitted solve failure / restore. |
| `SWG_STATE_CRC` | Release + Val | `0` \| `1` (`0`) | Record pre/post `SWG_STATE` CRC-32 in `swg_run.jsonl`. |
| `SWG_CUDA_ARCH` | Build (`scripts/host.sh`) | e.g. `61`, `86`, `89`, `120` | Native target SASS architecture (`${SWG_CUDA_ARCH}-real`). |
| `SWG_ADMIT` | **Validation builds only** | `implemented` *(ignored in release)* | Admit `gpu-implemented` rows (`ITRIAD=2`, `OPTG=3`, `ICUR=1`, unsealed archs). |
| `SWG_BACKEND` | **Validation builds only** | `cuda` \| `cpu` | Force backend in validation builds (`swg-replay` also reads it). |
| `SWG_M1POS_EXECUTOR` | **Validation builds only** | `levels` \| `graph` \| `coop` \| `queue` | Override M1-POS GPU executor. |
| `SWG_M1POS_MAPPING` | **Validation builds only** | `cta` \| `warp` \| `hybrid` | Override M1-POS thread mapping. |

---

## 4. Diagnosing a Refusal Programmatically (Python Recipe)

Never guess why a deck ran on Fortran or returned status `-4`. Parse `swg_run.jsonl` directly:

```python
import json, pathlib

lines = [json.loads(ln) for ln in pathlib.Path("swg_run.jsonl").read_text().splitlines() if ln.strip()]
header = lines[0]
dispatches = [r for r in lines[1:] if r.get("type") == "dispatch"]

for d in dispatches:
    if d["backend"] != "cuda":
        bad_rows = [r for r in d["gate_rows"] if r["status"] != "gpu-validated"]
        print(f"Dispatch #{d['n']}: backend={d['backend']} status={d['advance_status']}")
        print(f"  reason:   {d['reason']}")
        print(f"  blockers: {d['blockers']}")
        print(f"  non-validated rows: {bad_rows}")
```

Common machine-diagnosable refusals:
1. **`non-validated rows` contains `grid.type=regular is gpu-implemented`:** You ran either the parked `prod` binary (`libswg_host_prod.so`) or a release build compiled for an unsealed CUDA arch (`SWG_VALIDATED_CUDA_ARCHS`). Switch to strict `swangpu`, or test with `val/host/swangpu` + `SWG_ADMIT=implemented`.
2. **`reason` mentions `LADDS=1 (ADDDIS output) composed with ...`:** The deck's `BLOCK` requests a dissipation quantity (`DISSURF`, `DISBOT`, `DISWCAP`) on an unfixtured term combination. Either drop that diagnostic column or use `SWG_FALLBACK=cpu`.
3. **`non-validated rows` contains `current.icur=1`, `grid.type=curvilinear`, `setup.lsetup`, `wind.iwind=8`:** Feature is currently `gpu-implemented` (validation builds only); allow `SWG_FALLBACK=cpu` so embedded SWAN 41.51 Fortran computes the exact result seamlessly. (For `grid.type=unstructured` (`OPTG=5`) refused in `v2.4.0`, inspect `reason` for `unstruct_release_scope` — e.g., `WAVAGE>0`, `VARFR`, `VARWI`, `LADDS=1`, `DYNDEP=1`; for `GEN3 KOMEN` refused in `M1-POS`, check `IWIND=0+IWCAP=1`, `DRAG FIT`, `AGROW`, `IQUAD=0`, `LADDS=1`, or `XNL × KOMEN`; for `obstacles.numobs=>0` or `diffraction.idiffr=1` refused, inspect `reason` for `s2 release scope` — e.g., `LADDS != 0`, `KSPHER != 0`, `NSTATC != 0`, or `TRTYPE` outside `{0, 1}`.)

---

## 5. Safe Verification & Inverse Optimization Rules for Agents

1. **Always verify new decks against the pinned serial oracle (`oracle/build/serial/swan.exe`)** in isolated temporary directories — never overwrite reference case inputs or touch `external/`.
2. **Never trust exit code `0` alone for `swangpu`:** SWAN Fortran can exit `0` after writing a terminating error to `Errfile` without creating `norm_end`. Always assert **`norm_end` exists**, **`Errfile` is absent/empty**, and **`swg_run.jsonl` shows `advance_status == 0`**.
3. **Never silently relax tolerances or clamp values:** Strict mode (`--mode strict`) guarantees `0` bit diffs on validated paths. If a strict diff appears, capture a capsule (`SWG_CAPSULE`) and run `swg-replay --dump-phases` / `--diff-phases` to localize it.
4. **Cold-verify warm-started inverse finalists:** When running `FullPhysEngine` with `kFpInitWarm` (`ICOND=4`), always re-run final candidate bathymetries with `kFpInitCold` (and confirm with pristine serial SWAN 41.51) before publishing physical conclusions.
5. **Respect VRAM & host-RAM caps:** Query `FullPhysEngine::max_cases(vram_cap)` and `host_bytes_per_slot()` before sizing large batches (`B ≥ 64`) or use `solve_tiled()`.
6. **Check precision, stopping, and triad scope before interpreting diffs:** Always report iteration count, achieved percentage, and target percentage together; compare forced-iteration and free-stopping fields separately; see the committed-evidence [FP32 vs FP64, Convergence & Triads FAQ](validation.md#precision-convergence-triads-faq).
