# Operational Nesting (`swg-serve`) & Inverse Bathymetry Engine

Beyond drop-in single runs with `swangpu`, SWAN_GPU provides three persistent, zero-restart engines designed for **operational multi-forecast nesting**, **high-throughput batched inverse optimization**, and **gradient-based differentiable bathymetry & parameter inversion**:

1. **`swg-serve` (`src/nest/serve.h`) & `tools/swg-batch` (`tools/swg_batch/`):** Persistent warm-context NDJSON worker for `parent → nest` forecast chains (`12×` pairs = `24` bit-exact MAT-5 outputs in **`11.05 s`** on a single GTX 1080 Ti), plus the `v2.3.0` pure-stdlib `tools/swg-batch` CLI (`swanrun`, resumable `run --mode auto|serve|cli`, `compare`, `selftest`) that automatically batches compatible stationary sea states onto `swg-serve`.
2. **`FullPhysEngine` & `swg_batch` (`src/batch/batch_fullphys.h`, `src/roi/roi_capi.h`, `python/swg_batch/`):** Multi-group (`G ≥ 1`), VRAM-tiled inverse bathymetry & friction optimization engine with `ICOND=4` warm starts and zero-disk-I/O `swanout1`-exact VRAM ROI extraction.
3. **Differentiable SWAN (`libswg_adjoint.so` & `swg_batch.AdjointEngine`, upgraded in `v3.1.0`):** GPU-native reverse-mode adjoint engine (`SWG_ADJ_ABI_VERSION=1`, `mode="discrete"` & `mode="dia_implicit"` with `r=0.50` selective shift, persistent `SwgAdjEngine` + persistent ready-queue backward) computing exact gradients w.r.t. 2D bathymetry, friction, uniform or spatial `VARWI` wind, water level, breaking parameters, and boundary spectra, including `LTA` & `DCTA` triads (`2.12×–3.38×` `sm_61` / `3.20×–3.73×` C/Py, `3.18×–3.83×` `s2_cuda` on `sm_120` coastal reefs; `92.2%–96.3%` depth RMSE drop in a **synthetic twin** 16-parameter reef experiment on `sm_61` with noise-free SWAN observations vs `0/3` equal forward-eval FD `[M]`). See [Differentiable SWAN](differentiable-swan.md).

![SWAN_GPU Batched Throughput](assets/charts/throughput_batched.svg)

---

## 0. Scaling & Batch Planning for Inverse and Forecast Loops {#scaling-batch-planning}

Inverse bathymetry/parameter searches and multi-hour forecasts are the workloads that profit most from the GPU, because they are naturally **batches**: hundreds of variants of one basin that share the grid. Plan them as batches:

- **One basin, many variants, one batch:** seabed candidates, friction or forcing variants and forecast hours of one computational grid go into one `FullPhysEngine` batch (`active_cases[]`) or one `swg-serve` `run_stage21` call; per-case state is private, grid tables are shared.
- **Fill VRAM, not the clock:** measure the per-case VRAM slope once (`B=1`, `B=2`), then size `B` to `~85 %` of the card. Measured `[M]`: `96.5×` aggregate throughput vs serial on a GTX 1080 Ti at `B=396` (`88 %` of VRAM); `1,079.2×` batched throughput on an RTX 5090 at `B=1024` (`79 %` of VRAM) — see the [hero benchmark and guide](benchmarks.md#scaling-batch-planning).
- **`swg-serve` v4 (`v2.1.0+`) heterogeneous multi-depth / multi-mask hours & batched `SPECOUT`:** each hour of a `run_stage21` batch may carry its own water level (`wlev`) and `wet_mask` (`CGBOUN` re-binding) inside one `G=B` auto-sized tile (`heterogeneous_wlev: true`, `max_tile: "auto"`), with `0` CUDA graph rebuilds, `0` solve-loop device allocations, overlapped multi-thread CPU prep, SMEM-resident `DISSURF` (`dsxs_fast`), and optional stream-ordered GPU `POINTS` + `SPECOUT SPEC2D ABS|REL` extraction.
- **`tools/swg-batch` multi-sea-state orchestrator (`v2.3.0+`):** Recommended CLI for `.swn` directory sweeps, globs, CSV/JSON manifests, or `{{VAR}}` wave-energy matrices (such as automated / AI-agent sweep workflows like `swan-agent`). Wraps both persistent `swg-serve` (`--mode auto|serve`) and bounded `swangpu` pools (`--mode cli`), with `--dry-run`, `--resume`, bitwise `compare`, and consistent `SWG_BACKEND` forwarding across `swangpu`, `swg-serve --backend`, and receipts. Note the output contract difference: `--mode cli` emits every SWAN output declared in `INPUT` (`.mat`/`.tab`/`.spc`/`.hot`/`PRINT`), while served groups in `--mode serve` emit the `swg-serve` `BLOCK` `.mat` outputs only.
- **Caller interface & stability boundaries:**
  - **Public `v2.x` / `v3.x` stable contracts** *(additive-only, introduced in `v2.x` and continuing unchanged across `v3.x`, pinned by `tests/contracts/test_v2_contracts.py` `1059/1059` + live CPU/CUDA)*: `swangpu` / `swg_run.jsonl`, `swg-serve/1` NDJSON protocol (`hello`, `stats`, `load_stage21`, `run_stage21`, `unload_stage21`, `shutdown`, error envelopes), and `docker/Dockerfile` static lint.
  - **Recommended public batch CLI (`tools/swg-batch`):** Recommended for `.swn` directory sweeps and wave-energy matrices (e.g., `swan-agent`), covered by its own `55/55` unit suite (`tools/swg_batch/test_swg_batch.py`; not part of `test_v2_contracts.py`).
  - **Operational / internal APIs** *(may evolve with engine internals)*: `python/swg_batch` (`BatchEngine`, `RoiPlan`, `DeviceArray`, `tiler`, `guards`, and operational coastal hourly helpers) and internal C++ headers (`FullPhysEngine`). External integrations should target `tools/swg-batch` for `.swn`/matrix sweeps or `swg-serve/1` NDJSON for persistent single-grid multi-sea-state daemons unless direct in-memory VRAM bathymetry/friction mutation (`FullPhysEngine` / `python/swg_batch`) is required.
- **Warm-start continuation** (`ICOND=4`) shortens later inverse iterations; finalists are re-verified from a cold start.

## 1. Persistent Operational Nesting Server (`swg-serve`)

`swg-serve` keeps the CUDA context, parent/nest grids, `NGRID` extraction plans, `swanout1`-exact ROI plans, and pre-allocated device arenas warm across arbitrarily many forecast jobs — achieving **zero dynamic GPU allocations** during steady-state execution (`device_allocs` constant `13 / 13 / 13` across operational P4 runs).

### Command-Line Invocation

```bash
./build/cuda/swg-serve --backend cuda --allow-root /dev/shm --allow-root /path/to/work
```

| Flag | Default | Description |
|---|---|---|
| `--backend auto\|cuda\|cpu` | `auto` | Execution backend (`auto` selects CUDA when available). |
| `--allow-root DIR` | `/dev/shm` | Repeatable allowlist of absolute root directories for file I/O. All reads/writes use descriptor-relative confined I/O (`confined_fs.h`) that never follows symlinks below a root and publishes outputs atomically (`tmp + renameat`). |

### Wire Protocol (`swg-serve/1`, NDJSON on `stdin` / `stdout`)

- **Additive-only `v2.x` / `v3.x` stability contract:** Pinned keys, types, and transactional error envelopes (introduced in `v2.x`, continuing unchanged across `v3.x`) are verified against live release CPU & CUDA binaries by [`tests/contracts/test_v2_contracts.py`](https://github.com/science-to-gpu/swan_gpu/blob/main/tests/contracts/test_v2_contracts.py) (`1059/1059` probes + live sessions). New fields may be added in `v2.x` / `v3.x`, never removed or retyped.
- **One JSON object per line on `stdin` → one JSON object per line on `stdout`.**
- Unknown operations and unknown keys are refused fail-closed.
- Bulk arrays travel via files under `--allow-root` (e.g. `/dev/shm`) with exact byte lengths and CRC-32 validation — never Base64-encoded in JSON.
- Requests are **transactional**: any refused or failed request leaves live slots, plans, parents, and allocation counts untouched.

#### Core Operations

| Operation | Key Parameters | Purpose |
|---|---|---|
| `hello` | — | Returns `protocol` (`"swg-serve/1"`), `backend`, `device`, `cc`, `build`, `vram_free`, `vram_total`. |
| `load_m1pos` | `name`, `capsule`, `[as_parent]`, `[nautical]`, `[executor]`, `[mapping]` | Loads an M1-POS case capsule through the exact hosted feature gate (`gpu-validated` only in release builds). |
| `solve_m1pos` | `name`, `[extract_plan]`, `[apply_token]`, `[closed]`, `[job]` | Runs a cold solve, optionally extracting a device-resident nest boundary or applying a consumed boundary token. |
| `plan` | `name`, `parent`, `ngrid{xpn,ypn,alpn,xlenn,ylenn,mxn,myn}` | Pre-allocates an `NGRID` extraction plan and device boundary buffers once. |
| `extract` / `handoff` | `plan`, `slot` / `token`, `[fallback]` | Extracts `NESTOUT` into device memory (issuing a single-use random 64-bit token) and hands it off to the nest side. |
| `ingest` | `name`, `ascii{path}` \| `binary{path,bytes,crc32}` | Validates and uploads pre-transformed boundary spectra directly to device memory. |
| `load_p4` | `name`, `parents[B]`, `nests[B]`, `ngrid{...}`, `[parent_tile]`, `[nest_tile]`, `[executor]`, `[mapping]`, `[parent_roi]`, `[nest_roi]` | **Operational Batched P4:** Loads `B` distinct-forcing parent & nest capsules through the hosted feature gate, allocates batched executors (`B % tile == 0`), `NGRID` extractor, and `swanout1`-exact ROI plans once. |
| `run_p4` | `name`, `outputs{parent[B],nest[B]}`, `[parents[B]]`, `[nests[B]]`, `[job]` | **Operational Forecast Run:** Batched parent solves → device-resident `NESTOUT` extract → in-memory `BOUNDNEST1` apply → batched nest solves → GPU ROI → atomic `2B` MAT-5 file publish (`0` partial outputs on failure). |
| `load_stage21` | `name`, `capsule`, `[heterogeneous_wlev]`, `[max_tile]`, `[max_pin_bytes]`, `[streams]`, `[executor]`, `[mapping]`, `[prep_threads]`, `[nautical]`, `[roi]`, `[bottom]`, `[bottom_inpgrid]`, `[force_generic_adddis]`, `[specout]` | **Multi-Hour Coastal Serving (`v4`):** Loads a coastal basin capsule for heterogeneous `G=B` multi-depth/multi-mask batching (`0` graph rebuilds, `0` solve-loop device allocations; requires a fast-rebind-eligible template), optional SMEM `dsxs_fast` `DISSURF`, and optional reusable `POINTS` + `SPECOUT SPEC2D` extraction plan. |
| `run_stage21` | `name`, `hours[1..1024]`, `[group_by_wlev]`, `[job]` | Solves `1..max_hours` (`1024`) forecast hours per call in VRAM-sized tiles with overlapped CPU prep, writing atomic MAT-5 (`output`) and/or SWAN 41.51 2-D spectral ASCII (`specout_out`) files (split forecasts longer than `1024` hours across consecutive `run_stage21` calls). |
| `check_stage21_masks` / `unload_stage21` | `name`, `masks[]` / `name` | Validates per-hour `wet_mask` payloads without touching the GPU / releases all device and pinned host buffers for a loaded basin. |
| `stats` | — | Returns `jobs`, `errors`, `device_allocs`, `device_bytes`, `fallbacks`, `tokens_issued`, `tokens_consumed`, `stale_tokens`. |
| `shutdown` | — | Cleanly frees all device allocations and exits `0`. |

#### Example Operational `load_p4` / `run_p4` Session

```json
{"id":1,"op":"hello"}
{"id":2,"op":"load_p4","name":"tenerife_12x","parents":["/dev/shm/p00.swgc","..."],"nests":["/dev/shm/n00.swgc","..."],"ngrid":{"xpn":-17.0,"ypn":27.9,"alpn":0.0,"xlenn":1.2,"ylenn":1.0,"mxn":314,"myn":245},"parent_tile":12,"nest_tile":12,"executor":"graph","mapping":"hybrid"}
{"id":3,"op":"run_p4","name":"tenerife_12x","job":"forecast_12z","outputs":{"parent":["/dev/shm/out/p00.mat","..."],"nest":["/dev/shm/out/n00.mat","..."]}}
{"id":4,"op":"stats"}
{"id":5,"op":"shutdown"}
```

### `swg-serve` v4 (`v2.1.0+`): Heterogeneous Multi-Depth/Multi-Mask Batching (`G=B`), Pipelined Multi-Thread Serving & Batched `SPECOUT` {#swg-serve-v4-heterogeneous-batching}

Starting in `v2.1.0`, `load_stage21` / `run_stage21` pack hours with distinct effective depths (`BOTLEV + wlev`) and optional per-hour wet/dry masks on a shared bathymetry into a single VRAM-sized `G=B` tile (`ndepth = max_tile`) sharing one constant base-topology schedule — achieving **`0` CUDA graph rebuilds**, **`0` solve-loop device allocations**, multi-thread overlapped host preparation, automatic SMEM-resident `DISSURF` execution (`dsxs_fast`) on eligible decks, and optional stream-ordered GPU `POINTS` + `SPECOUT SPEC2D ABS|REL` ASCII output.

#### `load_stage21` Options

| Key | Type / Default | Behavior |
|---|---|---|
| `heterogeneous_wlev` | bool (`false`) | Set `true` to enable `G=B` multi-depth/multi-mask batching across distinct hourly water levels (`ndepth = max_tile`, single constant superset schedule); requires a base-topology fast-rebind-eligible template (`"fast_rebind": true`, refused fail-closed otherwise). |
| `max_tile` | `"auto"` or int `1..64` | With `heterogeneous_wlev: true`, `"auto"` (or `0`) auto-sizes `B <= 64` against free VRAM and the pinned host staging budget (`max_pin_bytes`). |
| `max_pin_bytes` | int (`1` byte .. `128 GiB`) | Explicit pinned host staging cap in bytes (`1` through `128 GiB`); omit to use the dynamic `/proc/meminfo` default (`clamp(MemAvailable / 4, 2 GiB, 12 GiB)`). |
| `streams` / `executor` / `mapping` | `1` / `"graph"` / `"warp"` *(when `heterogeneous_wlev: true` on CUDA)* | Defaults give one wide `G=B` CUDA Graph executor full VRAM and all SMs with `0` graph rebuilds. |
| `prep_threads` | int `0..64` (`0`) | Worker threads for parallel file reads, CRC-32 checks, wind interpolation (`SWRBC`/`SVALQI`), boundary parsing, next-tile prep overlap, and MAT-5 writes (`0` auto-sizes to `min(8, allowed_cpus)` via `sched_getaffinity`). |
| `force_generic_adddis` | bool (`false`) | Diagnostic switch that bypasses the SMEM-resident `dsxs_fast` kernel and forces generic `ADDDIS` for regression checks. |
| `specout` | object *(optional)* | `{"points_file": "<confined-path>" \| "xy": [[x, y], ...], "freq_kind": "abs"\|"rel", "projid": "...", "projnr": "..."}` (specify exactly one of `points_file` or `xy`; `freq_kind` defaults to `"abs"`). Builds a reusable GPU/CPU `POINTS` + `SPECOUT SPEC2D` extraction plan for validated variance densities (`VaDens`, `INRHOG=0`, `OFAC=1`); `INRHOG=1` / `EnDens` is refused fail-closed. |

#### `run_stage21` Per-Hour Keys & Fail-Closed Rules

Each `run_stage21` call accepts **`1..max_hours` (`1024`)** elements in `hours[]` (split longer forecasts into chunks of `<= 1024` hours). Each element of `hours[]` accepts:

- **`wlev`** *(required)*: scalar water level for the hour.
- **`wet_mask`** *(optional)*: per-hour wet/dry mask payload (validated via verbatim SWAN 41.51 `CGBOUN`/`PVALID`/`VALIDBP`/`SEPARAREA` logic).
- **`wind`** *(conditional on `IWIND`)*: **mandatory** when the deck has `IWIND != 0`, and **forbidden** (refused fail-closed) when `IWIND == 0`. `VARWI` selects gridded/file wind (`{"path", "bytes", "crc32", "format": "mcgrd" | "grid" | "inpgrid"}`, default `"mcgrd"`) vs uniform wind (`{"u10", "wdic"}`). Using `"format": "inpgrid"` requires `VARWI` and a capsule carrying `INPGRID WIND` geometry (`load_stage21` reports `"wind_inpgrid": true`, refused fail-closed otherwise).
- **`bnd`** *(required)*: boundary spectra object specifying exactly one of `"spc_paths"` (+ optional `"crc32s"`), `"swnb"`, or `"action_bin"`.
- **`output`** / **`specout_out`**: atomic MAT-5 output path and/or SWAN 41.51 2-D spectral ASCII output path (`0` byte differences vs pristine serial SWAN 41.51; optional point subset via `"specout_points_file"` or `"specout_indices"`).
  - When `specout` is loaded on `load_stage21`, each hour must provide **at least one** of `"output"` or `"specout_out"`.
  - Supplying `"specout_out"` without `load_stage21` `"specout"` is refused fail-closed.
  - Combining `"wet_mask"` with `"specout_out"` is refused fail-closed because the `SPECOUT` interpolation plan (`NestPlan`) uses static base `KGRPNT`.

!!! tip "Multi-Basin Scheduling with `max_tile: 'auto'`"
    When serving multiple distinct basins with `"max_tile": "auto"`, process basins **sequentially** — `load_stage21` → `run_stage21` (passing up to `max_hours` = `1024` forecast hours per call, splitting longer sequences into consecutive `<= 1024`-hour chunks) → `unload_stage21` — so each basin auto-sizes against the full free VRAM and pinned host staging budget rather than competing with other resident basins.

#### Example `load_stage21` / `run_stage21` / `unload_stage21` Session (Heterogeneous `G=B` + `SPECOUT`)

```json
{"id":1,"op":"hello"}
{"id":2,"op":"load_stage21","name":"coastal_parent","capsule":"/dev/shm/parent_base.0001.swgc","heterogeneous_wlev":true,"max_tile":"auto","streams":1,"executor":"graph","prep_threads":0,"specout":{"points_file":"/dev/shm/buoy_points.pts","freq_kind":"abs","projid":"COASTAL","projnr":"H01"}}
{"id":3,"op":"run_stage21","name":"coastal_parent","job":"forecast_12h","hours":[{"label":"h00","wlev":0.15,"wind":{"path":"/dev/shm/wind_h00.bin","bytes":80000,"crc32":"01234567","format":"inpgrid"},"bnd":{"spc_paths":["/dev/shm/bnd_h00.spc"]},"output":"/dev/shm/out/parent_h00.mat","specout_out":"/dev/shm/out/buoys_h00.spec"},{"label":"h01","wlev":0.42,"wind":{"path":"/dev/shm/wind_h01.bin","bytes":80000,"crc32":"89abcdef","format":"inpgrid"},"bnd":{"spc_paths":["/dev/shm/bnd_h01.spc"]},"output":"/dev/shm/out/parent_h01.mat","specout_out":"/dev/shm/out/buoys_h01.spec"}]}
{"id":4,"op":"unload_stage21","name":"coastal_parent"}
{"id":5,"op":"shutdown"}
```

<sub>Verification (`sm_61`, GTX 1080 Ti `[M]`): on a timed 16-hour multi-depth `with_dissurf` GPU regression, auto-tiled `swg-serve` v4 (`dsxs_fast`) runs in **`8.94 s`** vs `52.00 s` (`streams=4`, **`5.82×`**) and `101.48 s` (`streams=1`, **`11.35×`**) with `0` MAT CRC mismatches against the generic GPU `B=1` baseline; independently, the `v4` oracle gate (`197/197` PASS) verified `0` IEEE-754 bit differences against pinned serial SWAN 41.51 (`bbd804459840…`) across `63` raw-state C1 + `21` MAT checks, and parent `POINTS` + `SPECOUT` validation verified `0 / 3,670,830` SPECOUT byte diffs and `0 / 3,404,700` MAT bit diffs on 12-hour `ABS` (`AFREQ`) plus `0` byte diffs on separate 2-hour `REL` (`RFREQ`) validation vs serial (RTX 5090 `v2.1` timings `[U]`).</sub>

---

## 2. Batched Inverse Bathymetry & Friction Engine (`FullPhysEngine`)

Coastal reverse-terrain optimization (such as multi-satellite + webcam surf-spot bathymetry and reef/sand friction inversion) requires evaluating **64–100+ candidate seabeds per optimization step** across multiple wave/tide scenes with near-zero inter-batch latency.

Because SWAN's 4-sweep Gauss–Seidel solver with wet/dry shorelines and `SWPSEL` switches is piecewise non-smooth, `FullPhysEngine` (`src/batch/batch_fullphys.h`) is architected for **high-parallelism black-box, evolutionary, EnKF, CMA-ES, surrogate, or AI-proposed batch optimizers**:

### Key Capabilities

- **Arbitrary VRAM-Tiled Batching (No 64-Case Cap):** `solve_tiled(slots, n, vram_cap, ...)` automatically partitions large batches into exact `max_cases(vram_cap)` tiles using `m1pos_budget_bytes()`. Tiling is verified **bit-identical** to untiled execution.
- **`G ≥ 1` Bathymetry & Friction Groups:** Factorizes `K` candidate beds × `M` swell/tide scenes (`G=1` zero-overhead shared tables when one bed is scored across `M` scenes; `G>1` distinct beds/tides/friction maps within one batch).
- **Staged Atomic Updates with Rollback (`update_bathymetry` & `update_friction`):**
  - Accepts host or CUDA device `BOTLEV` (`float[MCGRD]`, positive downward; `DEP = BOTLEV + WLEV`) and `FRCOEF` (`IBOT=2` Collins `cfw` or `IBOT=3` Madsen `kn` on `VARFR` decks).
  - Completely rebuilds every depth/friction-dependent table (`KWAVE`, `CGO`, `SINH2`, `SBOT`, `SSURF`, `DCTA` `dep2`, wet/dry mask, `SWGEOM`, level DAG) under a strictly increasing **`table_epoch`**.
  - On any failure (non-finite input, out-of-range, admission refusal, OOM), the live group, its tables, and all slot states remain **byte-identical**.
  - Before every launch, `fp_epoch_check(executor_epoch, group_epoch)` guarantees a solve can never execute against stale tables.
- **Explicit `ICOND=4` Warm-Start Continuation + Cold Finalist Verification:**
  - `kFpInitCold`: Exact SWAN cold start (`SPREDT` predictor + `PRECOR` iteration-1 overrides).
  - `kFpInitWarm` / `kFpInitResetFrom`: Explicit SWAN `INIT HOTSTART` (`ICOND=4`: re-applies boundary spectra, disables `SPREDT` and `PRECOR`, resets `SWSTPC` convergence history).
  - **Best practice:** Use warm starts during iterative exploration, then always re-evaluate top finalists with `kFpInitCold` against serial SWAN 41.51.
- **Compact Host-RAM Footprint:** Keeps only **1** `AC2` snapshot per slot in host RAM (lazy upload assembly into one shared staging buffer) — cutting `TNF-MART-5 B=100` host RSS from `>20 GB` down to `7.46 GiB`.

### Core C++ API (`swg::batch::FullPhysEngine`)

```cpp
#include "batch/batch_fullphys.h"

swg::batch::FpConfig cfg;
cfg.backend = "cuda";
cfg.executor = "levels";     // levels | graph | coop | queue
cfg.capacity = 64;           // arbitrary resident slot count
cfg.ngroups = 2;             // G bathymetry / friction groups
cfg.wlev = 0.0f;             // SET LEVEL of base deck

swg::batch::FullPhysEngine eng;
std::string err;
if (!eng.create("base_deck.0001.swgc", cfg, &err)) { /* fail closed */ }

// Update bathymetry (host or device pointer) and optional spatially variable friction
eng.update_bathymetry(/*group=*/0, botlev_ptr, mcgrd, /*wlev=*/0.4f, &err, /*is_device=*/false);
if (eng.has_friction_plane()) {
  eng.update_friction(/*group=*/0, frcoef_ptr, mcgrd, &err, /*is_device=*/false);
}

// Arm slots (cold or ICOND=4 warm-start) and solve with automatic VRAM tiling
for (int i = 0; i < 64; ++i) eng.init(i, swg::batch::kFpInitCold, -1, &err);
std::vector<swg::batch::FpReceipt> receipts(64);
swg::batch::FpTiling tiling;
eng.solve_tiled(slot_ids.data(), 64, /*vram_cap=*/8ULL << 30, receipts.data(), &tiling, &err);

// Extract swanout1-exact ROI observables directly without disk I/O
swg::batch::FpRoi roi;
eng.roi_extract(/*slot=*/0, SWG_ROI_BACKEND_CUDA, /*bnaut=*/1, /*inrhog=*/1, &roi, &err);
```

---

## 3. Direct-VRAM `swanout1`-Exact ROI Extraction & Python `swg_batch`

The ROI extractor (`src/roi/roi_capi.h`, exposed to Python via `python/swg_batch/`) computes **12 exact SWAN 41.51 `BLOCK 'COMPGRID'` quantities** straight from resident `AC2` and `COMPDA` device arrays with **zero disk I/O**, zero full-grid transfers, and zero-copy **DLPack** export to PyTorch / JAX / CuPy / NumPy:

| Enum (`SwgRoiQty`) | SWAN Name (`IVTYPE`) | Physical Meaning | Exception (`OVEXCV`) |
|---|---|---|---:|
| `SWG_ROI_HS` | `Hsig` `[10]` | Significant wave height `4√m0` (trapezoid + tail) | `-9` |
| `SWG_ROI_TM01` | `Tm01` `[11]` | Mean wave period `2π m0/m1` | `-9` |
| `SWG_ROI_RTP` | `RTpeak` `[12]` | Discrete peak period `2π / σ_peak` | `-9` |
| `SWG_ROI_TPS` | `TPsmoo` `[53]` | Parabolic 3-bin smoothed peak period | `-9` |
| `SWG_ROI_DIR` | `Dir` `[13]` | Energy-weighted mean direction (`BNAUT`, `DEGCNV`) | `-999` |
| `SWG_ROI_DSPR` | `Dspr` `[16]` | Directional spreading | `-9` |
| `SWG_ROI_QB` | `Qb` `[8]` | Breaking wave fraction (matches foam/breaker imagery) | `-1` |
| `SWG_ROI_DISSURF` | `Ssurf` `[55]` | Surf-zone breaking dissipation (`×ρg` if `INRHOG=1`) | `-9` |
| `SWG_ROI_UBOT` | `Ubot` `[6]` | Bottom orbital velocity `√2 · Urms` | `-10` |
| `SWG_ROI_PDIR` | `PkDir` `[14]` | Peak wave direction | `-999` |
| `SWG_ROI_DEP` | `Depth` `[4]` | Total water depth (`BOTLEV + WLEV`) | `-99` |
| `SWG_ROI_URMS` | `Urms` `[34]` | RMS bottom orbital velocity | `-9` |

Optional **sparse 2-D action spectra `AC2(id, is)`** can be extracted simultaneously at selected virtual buoy ROI nodes, together with co-located `SwgRoiPeakWitness` diagnostics and wet masks (`wet_mask[nactive][n_roi]`).

### Python `swg_batch` Quick Reference (`python/swg_batch/`)

```python
import swg_batch

# Components exported by python/swg_batch/__init__.py:
#   swg_batch.BatchEngine   -> persistent coastal inverse-batch engine (libswg_batch.so)
#   swg_batch.AdjointEngine -> lazy-loaded reverse-mode differentiable SWAN engine (libswg_adjoint.so, v3.0.0+)
#   swg_batch.RoiPlan       -> swanout1-exact GPU/CPU ROI observable extraction
#   swg_batch.DeviceArray   -> CUDA buffer + zero-copy DLPack producer
#   swg_batch.from_dlpack   -> zero-copy consumer for NumPy / PyTorch / JAX / CuPy
#   swg_batch.tiler         -> explicit VRAM auto-tiling planner
#   swg_batch.guards        -> fail-closed config, receipt, and nest-boundary validators
```
