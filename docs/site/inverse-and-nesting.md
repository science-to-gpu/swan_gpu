# Operational Nesting (`swg-serve`) & Inverse Bathymetry Engine

Beyond drop-in single runs with `swangpu`, SWAN_GPU provides two persistent, zero-restart engines designed for **operational multi-forecast nesting** and **high-throughput video/satellite-driven reverse-terrain optimization**:

1. **`swg-serve` (`src/nest/serve.h`):** Persistent warm-context NDJSON worker for `parent → nest` forecast chains (`12×` pairs = `24` bit-exact MAT-5 outputs in **`11.05 s`** on a single GTX 1080 Ti).
2. **`FullPhysEngine` & `swg_batch` (`src/batch/batch_fullphys.h`, `src/roi/roi_capi.h`, `python/swg_batch/`):** Multi-group (`G ≥ 1`), VRAM-tiled inverse bathymetry & friction optimization engine with `ICOND=4` warm starts and zero-disk-I/O `swanout1`-exact VRAM ROI extraction.

![SWAN_GPU Batched Throughput](assets/charts/throughput_batched.svg)

---

## 0. Scaling & Batch Planning for Inverse and Forecast Loops {#scaling-batch-planning}

Inverse bathymetry/parameter searches and multi-hour forecasts are the workloads that profit most from the GPU, because they are naturally **batches**: hundreds of variants of one basin that share the grid. Plan them as batches:

- **One basin, many variants, one batch:** seabed candidates, friction or forcing variants and forecast hours of one computational grid go into one `FullPhysEngine` batch (`active_cases[]`) or one `swg-serve` `run_stage21` call; per-case state is private, grid tables are shared.
- **Fill VRAM, not the clock:** measure the per-case VRAM slope once (`B=1`, `B=2`), then size `B` to `~85 %` of the card. Measured `[M]`: `96.5×` aggregate throughput vs serial on a GTX 1080 Ti at `B=396` (`88 %` of VRAM); `1,079.2×` batched throughput on an RTX 5090 at `B=1024` (`79 %` of VRAM) — see the [hero benchmark and guide](benchmarks.md#scaling-batch-planning).
- **`swg-serve` v2 hours with changing wet/dry areas:** each hour of a `run_stage21` batch may carry its own `wet_mask`; SWAN 41.51's `CGBOUN` logic re-binds the active grid per hour without GPU re-allocation, so tides do not break the batch.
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
#   swg_batch.RoiPlan       -> swanout1-exact GPU/CPU ROI observable extraction
#   swg_batch.DeviceArray   -> CUDA buffer + zero-copy DLPack producer
#   swg_batch.from_dlpack   -> zero-copy consumer for NumPy / PyTorch / JAX / CuPy
#   swg_batch.tiler         -> explicit VRAM auto-tiling planner
#   swg_batch.guards        -> fail-closed config, receipt, and nest-boundary validators
```
