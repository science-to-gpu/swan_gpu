# ADR-0005 — High-Throughput Inverse / Batch Simulation Pipeline (Design v1.6)

Status: **accepted** 2026-12-05 (owner mission requirement: video-driven surf-spot bathymetry & parameter reverse engineering; reviewed and revised per primary critic `gpt-6.2-astra` in `docs/consortium/adr0005_review_astra.md`, ledger L0057).
`docs/KERNEL_DESIGN.md` v1.2 + ADR-0002 + ADR-0003 + ADR-0004 + this ADR = **v1.6**.

## 1. Mission Requirement (Owner, 2026-12-05)
A core downstream application of SWAN_GPU is **simulation parameter & seabed reverse engineering**: given video-derived surf-spot observables (`Hs`, period, direction, breaking zone) across multiple swell/wind/tide days, run loss-driven optimizers or AI-proposed batches of hundreds to thousands of variants to invert seabed (`BOTLEV`) and physics parameters (`PBOT`, `PSURF`, `PWCAP`, etc.) for spot-specific forecasting.

This requires: (1) VRAM-limited parallel batching without artificial 64-case caps; (2) fast in-VRAM updates of bathymetry, water levels, forcing, and physics parameters without process restarts or Fortran re-parsing; (3) explicit seeded/warm-start continuation with honest provenance; and (4) compact direct ROI observable extraction straight from VRAM with zero disk I/O.

## 2. Binding Architectural Hooks (Astra-Revised)

### 2.1 Checked Resident Batch Tiles & Stable Case IDs (`m1a-perf` — immediate)
- Replace `uint64_t casemask` (`texec_cuda.cu:33`, hard-capped at `B <= 64`) with checked `const int32_t* active_cases, int32_t nactive` distinguishing: (a) logical optimizer IDs, (b) stable resident case slots (`0..capacity-1`), and (c) compact active ordinals (`0..nactive-1`).
- Validate the entire active list before mutating state (unique, in range, `0..capacity`; empty is a no-op). Index spectra, columns, physics, histories, counters, failure status, and ROI by **stable slot**; compact active slots only after the last sweep and stopping decision, preserving retired results until consumers finish.
- Generalize `exec_limits.h` (`exec_shape`, `plan_levels`, `plan_resident`, `helper_blocks`, `validate_active`) for the real point workspace: at **create**, checked 64-bit products enforce `max_sweep_tasks × resident_capacity <= INT32_MAX` (and queue `instances + workers <= INT32_MAX`), plus full R1 VRAM admission (`AC2`, `AC1`, group tables, queue/graph/runtime, bounded scratch, ROI). Exceeding VRAM tiles or returns a named refusal.
- Apply ADR-0004 §4: 0 global slots for wholly SMEM-resident profiles; fallback ≤ `min(ready_instances, admitted_workers)` with exclusive worker slots via chunking/grid-stride (never modulo aliasing). Price retirement explicitly (boundary H2D/D2H, graph updates, wall); test `0/1/63/64/65`, sparse reversed IDs, duplicate refusal, and untouched retired slots.

### 2.2 Multi-Level Read-Only Sharing Keyed by Actual Inputs (`m1a-perf` view + post-`M1-POS` `m2-inverse`)
- **Zero-overhead `G=1` specialization (`m1a-perf`):** When all active cases share one effective-depth epoch (`G = 1`), dispatch a compile-time direct-pointer AOT view (zero `case_geom[icase]` dependent load in the hot path; verified by identical generated loads and paired B=1/8 timings). For `G > 1` (`m2-inverse`), validate every group ID and resolve base pointers once per task via `case_geom[active_cases[a]]`.
- **Key every read-only table by its true inputs (never by `BOTLEV` alone):**
  - Separate **bottom level (`JBOTLV`)** from **effective depth (`JDP2 = JBOTLV + WLEV/JWLV`)**: two days with the same seabed but different tides have different effective depths (`K × M` epochs when tides vary; `swanmain.ftn:5152-5195,7359-7384`).
  - Key dispersion (`KWAVE`, `CGO`, `SINH2`) by effective depth, spectral grid, gravity, `DEPMIN`, and dispersion options.
  - Key `FAC3WW` triad tables (`QTRI1`/`QTRI2`; `QTL1/2` worker-local) by their true epoch (`IT=1` or `DYNDEP`, clear-water `KSCIP1`, depth, scheme-specific `PTRIAD`).
  - Keep ALL case-writable state private per case (all writable `COMPDA` columns with effective-option alias map, `AC2`/`AC1`, boundary `BGRIDP`/`JHSIBC`, saved scalars like `MODGAM`, convergence histories, failure flags). Switches changing storage, column maps, source order, or solver require a newly admitted plan.

### 2.3 Exact-Order Safety Under Mutable Depth & GPU `update_bathymetry()` (post-`M1-POS` `m2-inverse`)
- **Scope of structural superset proof:** Admitted regular 2-D, non-wrapped transport path with immutable `XCGRID/YCGRID/KGRPNT` (bottom exception mask mapped to slot 1 by `SWDIM` stays fixed; changed exception masks require host remap or refusal) and fixed sweep bounds. Curvilinear (`OPTG=3`), spherical, currents, obstacles, repeating seams, and S&L remain behind their own qualified gates (`design §4.1`).
- **Preserve full geometric slots for rewetting:** Never overwrite `k[6]/k[7]` with slot 1 or zero out eligible geometry metrics on an initial downgrade (`tcase.cpp:563-595`), and never prune the queue/topological DAG from initial wet/dry flags (`tsolve.cpp:182-204`). Refresh `kTDry`, `kTCadZero` (using `DEP1` on slots 1..5!), `kTSordup` (using `DEP2`/`DEP1`), and `SWPSEL` sectors/bounds/no-bins **from the actual epoch** across every affected neighboring task in all 4 sweeps (no assumed positive-`CGO` invariance). Retain fail-closed refusals for zero projections, single-bin/unsupported sectors, `SND < 1e-6`, and threshold ties until covered by fixtures.
- **Validation & honest pricing:** Require resolved-address RAW/WAR/WAW checks, shuffled levels, and random legal topological orders vs serial for `wet→dry→wet`, `BSBT→SORDUP`, dry/missing overlap, and `DEP1 != DEP2`. Benchmark GPU `update_bathymetry()` with dimensioned memory/transfer/sync numbers (no assumed `< 0.5 ms` promises); `strict` stays on host reference tables until GPU tables match bitwise, `prod` qualifies under ADR-0004 §3.

### 2.4 Persistent Batch Session ABI, Seeded/Warm Continuation & Exact ROI Outputs (post-`M1-POS` `m2-inverse`)
- Separate handle-owned C ABI (`src/abi/swg_batch.h`, zero breaking change to `swangpu`): explicit arena, stream/event ordering, capacities, per-case error/status, immutable published epochs between solves (splitting shared groups when editing a subset; preventing mutation during reads; excluding failed/exhausted cases from optimizer losses).
- **Exact init & continuation semantics:**
  - `INIT_COLD`: follows the deck (`ICOND=1` nonstationary `SWINCO`; stationary `ICOND != 4` runs iteration-1 `SPREDT` and `PRECOR` when `IWIND >= 3`).
  - `INIT_WARM` / `INIT_RESET_FROM(src)`: explicitly defined as seeded stationary solves with explicit `ICOND=4` (skipping `SPREDT`/`PRECOR`), reapplying boundaries, rerunning `INSAC` on the seed, resetting `SWSTPC` 3-level curvature history (`HSAC/SACC(0,1,2)`), `HSDIFC/TMDIFC`, `JDHS/JDTM`, wet counts, and `MODGAM` (or restoring `MODGAM`/`JGAMMA` for true continuation). Qualified against serial hot-start fixtures; provenance records source/epoch/init/stop/FP build; finalists ALWAYS undergo independent cold-start verification against serial SWAN 41.51.
- **Exact SWAN ROI extraction (`swg_batch_extract_roi`, gated against `swanout1.ftn`):**
  - Off-grid locations interpolate action **before** spectral diagnostics (`SWOINA`), saved columns via `SWIPOL` with `CROSS`/depth rules; match `OVEXCV`, `OUTPAR` frequency windows, and density/frame units.
  - Exact definitions: `HS` (`4√m0` via `SWOEXA` trapezoid + tail, NOT `JHS`), `TM01` (energy/angular-frequency ratio with tails & `|σ+k·U|`), distinct peak period IDs `RTP` (type 12, bin peak) vs `TPS` (type 53, 3-bin parabolic fit with endpoint/empty rules), `DIR`/`DSPR` (energy-weighted circular components + `ALCQ`/`BNAUT`/`DEGCNV`), `QB` (`JQB`, excluded when undefined), `DISSURF` (`JDSXS` type 55, `×ρg` when `INRHOG=1`), `UBOT` (`√2 × JUBOT`; `URMS = JUBOT`).
  - Explicit ROI byte sizing (`4 × B × N_roi × n_qty` + masks/slices; compact/device/tiled transfers) + thin external Python/NumPy/DLPack wrapper (`python/swg_batch.py`, honoring DLPack streams/ownership; zero Python inside `libswg`).

## 3. Roadmap Placement (Protects `M1-POS`)
1. **Now (`m1a-perf`):** ONLY checked `active_cases[]` stable-slot indexing (§2.1) and compile-time `G=1` direct-shared view specialization (§2.2) inside the unified `Executor<PointFn>` — zero delay to `M1-POS`, all existing `m1a-perf` gates unchanged.
2. **M1b → `M1-POS`:** Haringvliet + Canairy parent V3 on GPU + measured P1 (plus `m0-floor` 12-pair `CANAIRY-FLOOR`; ROI parity alone never scores P4).
3. **Post-`M1-POS` (`m2-inverse` lane):** Dedicated gated lane delivering `G > 1` effective-depth/parameter groups, GPU `update_bathymetry()`, persistent `swg_batch_*` C ABI, `INIT_WARM`/`INIT_RESET_FROM`, exact `swanout1`-gated `swg_batch_extract_roi`, and external Python/DLPack binding for surf-spot inversion.
