# Architecture & Verification Ladder

SWAN_GPU is engineered around three binding architectural decisions ([`docs/KERNEL_DESIGN.md`](https://github.com/science-to-gpu/swan_gpu/blob/main/docs/KERNEL_DESIGN.md)): **ahead-of-time native C++/CUDA** (no JIT, no Python framework), **SWAN's own Fortran front end as host**, and **exact-order level-scheduled Gauss–Seidel**.

![SWAN_GPU VRAM Budget and Architecture](assets/charts/vram_and_architecture.svg)

---

## 1. Ahead-of-Time Single-Source C++17 / CUDA Core (`libswg`)

- **Zero Runtime Compilation:** Every device kernel is compiled ahead of time by `nvcc` into native SASS cubins (`CMAKE_CUDA_ARCHITECTURES="${SWG_CUDA_ARCH}-real"`). Release audits verify **`0` embedded PTX files** (`cuobjdump -lptx`), ensuring deterministic `< 0.5 s` cold starts even with `CUDA_DISABLE_PTX_JIT=1`.
- **Single-Source Point Functions (`src/phys/*.h`):** Every SWAN physics routine is written once in a restricted C++17 device subset (no heap allocation, no exceptions, no virtual dispatch, no STL, no hidden statics) annotated with exact SWAN 41.51 source provenance (e.g., `// SWAN 41.51 swancom2.ftn:326 SBOT`), compiling identically for both the **CUDA** and **CPU** backends.
- **Per-Expression Precision Discipline:** Storage types, literal suffixes, conversions, and accumulators match SWAN 41.51 expression by expression (default `REAL*4`, with explicit `double` intermediates only at SWAN's own `DOUBLE PRECISION` sites such as breaking scalars, mesh gradients, and FFTs). Strict builds disable FMA contraction (`--fmad=false`) to match `gfortran -O`.

---

## 2. Exact-Order Level-Scheduled Gauss–Seidel

SWAN solves the spectral action balance equation with an implicit upwind 4-sweep Gauss–Seidel loop per iteration (`swancom1.ftn:SWCOMP`), where each grid point `(ix, iy)` reads already-updated action densities from its upwind neighbors in the current sweep.

Naive Jacobi parallelization changes convergence trajectories and alters wave heights. Instead, SWAN_GPU computes the **exact dependency DAG** of each sweep so every read sees the **exact serial oracle version**:

- **Structured Wavefronts (`OPTG=1`):** For `BSBT` (upwind slots 2/3) and `SORDUP` (upwind slots 2/3/6/7), anti-diagonal wavefront levels expose massive parallelism across grid points and across batched cases (`B`) while strictly preserving serial read versions.
- **Unstructured Exact Upwind DAG (`OPTG=5`, `gpu-validated` in `v2.4.0` within `unstruct_release_scope`):** Captures the exact 1-ring `flist` vertex RAW + WAR conflict graph (proven on `497/497` tests where naive OpenMP fronts exhibit same-front WAR races, plus `8/8` hosted `OPTG=5` decks including TU Delft `f32harin` with `0` bit diffs on both `sm_61` and `sm_120`).
- **Four Pluggable GPU Executors (`src/core/executor_cuda.cuh`):**
  - `levels`: Host-driven level-by-level kernel launches.
  - `graph`: CUDA Graph capture/replay eliminating host launch latency (used by `11.05 s` Operational P4!).
  - `coop`: Cooperative-group grid-synchronized persistent kernel.
  - `queue`: Lock-free device ready-queue dynamic wavefront scheduler (best for large `B=64` batches on high-SM GPUs like RTX 5090).
- **Thread-to-Point Mappings:** `cta` (1 thread block per point — lowest latency for `B=1`), `warp` (1 warp per point — highest throughput for `B ≥ 4`), and `hybrid` (adaptive per level).

---

## 3. Zero-Spill Shared-Memory Phase Engine (`kM1ModeFast`)

Full-physics SWAN (`SWIND5` + `SWCAP7` + `SBOT` + `SSURF` + `SWSNL2` DIA + `SWDCTA` triads + `SPROSD`/`ACTION`/`SOLMAT` Thomas solve) touches hundreds of per-point spectral bins. A monolithic kernel spills heavily to local memory.

SWAN_GPU factors the point solver (`src/phys/m1pos_fast.h`) into compact `__noinline__` shared-memory-resident phase helpers with overlaid scratch planes:

- **Region A (Persistent SMEM Header):** Point scalars, `s_wcap[msc]`, `s_alim[msc]`, and optional `s_cttmp[mdc]`.
- **Region B (Overlaid SMEM Spectral Planes):** 3 planes on `WarpLane` (`15.5–15.7 KiB/block` → 3 blocks/SM = 12 warps/SM on 48 KiB `sm_61`!), 4 planes on `BlockLane` (`5.0 KiB/block`), reusing `[s_E, s_san, s_sap]` → `[s_ra, s_da, s_ua/s_sol]`.
- **Sector-Only Loops:** Iterates strictly over the active sweep sector (`ndir × msc = 288` bins instead of `1,152` = `4×` fewer inner iterations).
- **Compile-Time `NoDia` Specialization (`M1FastVariant::kSmemNoDia`):** Cases with `IQUAD=0` (such as Canairy/Tenerife nests) compile with zero DIA registers, code, or scratch.
- **Conditional Stored `QTL2` with Automatic OTF Fallback:** Precomputes `SWDCTA` triad coefficients on device when `≤ 256 MiB` and within budget (`0` bit diffs vs on-the-fly `dcta_regen_qtl2`), automatically falling back to on-the-fly computation at `10^6`-point scale to stay within the `7.2 GB` R1 VRAM cap (`6.53 GB` measured).
- **Hard Compile-Time Zero-Spill Enforcement:** Optimized builds enforce `-Xptxas=-warn-spills,-warn-lmem-usage,-Werror` (`91–96` level regs on `sm_61`, `109–123` on `sm_120`, **`0 B` spills / `0 B` stack / `0 B` local memory**).
- **Device-Side Convergence Reduction:** Computes `INSAC`/`SWSTPC` on device, transferring only `64 B/case/iter` to host instead of full grids (`0` dynamic device allocations inside the iteration loop).
- **SMEM-Resident `DISSURF` Fast Path (`dsxs_fast`, `v2.1.0+`):** Eligible full-circle (`FULCIR != 0`) `LADDS=1` decks with `ISURF >= 1`, `IFRSRF=0`, no dynamic-depth frequency shift (`DYNDEP+ITFRE`) or S&L (`PROPSC=3`), and no unaliased extra `ADDDIS` targets beyond `DISSURF` (`JDSXS`) and SWAN's permanent `JDISS`/`JLEAK` execute inside `M1PosFast` (`NoDia`: `95` registers `WarpLane` / `94` `BlockLane`; `DIA`: `96/96` registers; `0` register spills, `0` extra shared-memory bytes) instead of the `211`–`215`-register generic `ADDDIS` kernel (`force_generic_adddis: true` forces generic `ADDDIS` for diagnostics; other `LADDS=1` combinations stay on the generic path automatically).
- **Heterogeneous `G=B` Depth-Epoch Execution (`v2.1.0+`):** In `swg-serve` v4 (`heterogeneous_wlev: true`), each tile slot carries its own effective depth (`BOTLEV + wlev`) and optional per-hour `wet_mask` (`ndepth = max_tile`) while sharing one constant base-topology superset schedule — delivering **`0` CUDA graph rebuilds** and **`0` solve-loop device allocations** across varying multi-hour tidal sequences.
- **Stream-Ordered Arbitrary-Point `POINTS` + `SPECOUT` Extraction (`v2.1.0+`):** `CudaExtractor::run_stream()` and `CudaExtractor::fetch_raw_stream()` (`src/nest/nest_cuda.h`) extract SWAN 41.51 2-D spectral variance densities (`VaDens`, `INRHOG=0`, `OFAC=1`, `ABS`/`REL`) directly on the solve stream without a global device sync (`0` byte differences vs pristine serial SWAN 41.51; `INRHOG=1` / `EnDens` is refused fail-closed).
- **2-Ring SMEM Exact 4-Wave (`S_nl4` / WRT / XNL) + Pre-Sweep Hoisting (`v2.2.0`):** `k_xnl_2ring_smem` (`blk=128` on `sm_61` / `blk=160` on `sm_120`, `13.5 KiB` shared memory, `64` registers, `0` spills / `0 B` local memory / `0` PTX across `4/4` DSOs on both `sm_61` and `sm_120`, `7` / `6` active CTAs/SM, plus native `sm_120` opt-in SMEM verified up to `88,016 B` / `86 KiB` at `msc=56, mdc=108`) eliminates legacy `914,472 B/pt` (`893.0 KiB/pt`; `8.52 GiB` on `10k` pts) global pair scratch completely (`0 B/pt` global pair scratch, `1.03 MiB` compact active `XnlRec48` plan slab) and hoists all eligible wet points into at most `4` dense whole-grid passes per iteration fused directly into `M1-POS` (`kSmemMemnl4`, `0` solve-loop allocations, `0 / 11,880` direct verbatim Fortran `XNL_MAIN` `.o` diffs + `0 / 66,240` CUDA-vs-CPU-2Ring diffs, and `+0.07%` / `+0.40%` paired delta on non-XNL DIA Haringvliet sweeps on `sm_61` / `sm_120`).
- **GPU-Native Differentiable SWAN (`libswg_adjoint.so`, `v3.0.0` / upgraded `v3.1.0`, ADR-0009):** Independent shared library (`SWG_BUILD_ADJOINT=ON` in Release FP32, `SONAME=libswg_adjoint.so.1`, exact `13` C99 symbols, `0` RPATH/PTX/spills, `7+7+2` forward cubins bit-identical on both `sm_61` and `sm_120`) reversing the level-scheduled upwind sweep DAG via zero-atomic downwind pulls (`R_bar` + iter-1 `P_bar`), persistent `SwgAdjEngine` + persistent ready-queue backward (`483` vs `24,252` launches, `13.98` vs `27.58 GB` D2D on `haringvliet01 B=8`), executed-Thomas transposes with 32-bit DIA frequency indices, binomial/Revolve checkpointing (`full_tape` / `revolve` / `host_spill`), sign-invariant refraction planes `(gx, gy)`, one-shot FP64 table pullback, and explicit `mode="discrete"` / `mode="dia_implicit"` with `v3.1.0` selective stability-thresholded shift `r = 0.50` (no silent fallback; `VARWI=1` GPU & `ITRIAD=1` `LTA` verified on both `sm_61` and `sm_120`). See [Differentiable SWAN](differentiable-swan.md).

---

## 4. The Validation Ladder (`V0` → `V5`)

No GPU routine is ever promoted to `gpu-validated` without climbing the full bottom-up validation ladder against the pristine serial SWAN 41.51 oracle:

| Level | Scope | What Must Pass |
|---|---|---|
| **`V0` Unit & Savepoint** | Individual point/source routines (`SBOT`, `SSURF`, `SWIND`, `SWCAP`, `SWSNL2`, `SWDCTA`, etc.) | Bit-exact replay on both CPU and CUDA against instrumented oracle savepoints or verbatim compiled SWAN 41.51 `.o` objects + live mutation tests proving every comparator catches injected faults. |
| **`V1` Point-Phase** | Full single-point phase sequence (`swg-replay --dump-phases`) | Bit-exact intermediate state after every phase (`SPREDT`, `SINTGRL`, `SOURCE`, `ACTION`, `SOLMAT`, `EMAX`, `PHILIM`). |
| **`V2` Sweep Lockstep** | Whole-grid multi-sweep / multi-iteration solver | Bit-exact `AC2` and `COMPDA` after every sweep in both free-running and resynchronized modes, across `levels`/`graph`/`coop`/`queue`, `cta`/`warp`, permuted within-level orderings, and `B=1`/`B=8`/`B=65`. |
| **`V3` Hosted End-to-End** | Drop-in `swangpu` vs pristine `swan.exe` | Every output file (`.mat`, `.tab`, `.spc`, `.hot`, and `PRINT` sans `SWG:` line) byte-identical (`swgcmp --mode strict`), plus `compute-sanitizer` `memcheck`/`racecheck` (`0` errors) and fail-closed refusal tests. |
| **`V4` Relaxed-FP Envelope** | Optional fast-math `prod` profile *(currently parked)* | Pre-registered per-observable physical tolerance bands. Parked since `v2.0.0` (and in `v3.1.0`) because strict kernels already run within `6%–14%` of `prod`. |
| **`V5` Operational & Inverse Gates** | Persistent `swg-serve` P4 & `FullPhysEngine` inverse workflows | `24/24` MAT-5s `0` bit diffs (`≤ 15 s`), `5/5` Tenerife profiles bit-exact, `B=64–100` inverse workflows with `0/30` anchor diffs, `2/2` cold finalists identical, and `0` loop allocations. |
