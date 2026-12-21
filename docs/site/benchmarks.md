# Benchmarks & Oracle Fidelity

Every number on this page is a **measured `[M]` result** recorded in [`docs/site/data/benchmarks.json`](data/benchmarks.json) and [`docs/site/data/community_validation.json`](data/community_validation.json) from verified runs against **pristine serial SWAN 41.51** (`gfortran -O`, no FMA contraction, tarball SHA-256 `325c229f...`, serial oracle pin `bbd80445...`). For live 2D coastal wavefield comparisons and the 14-deck community testbank parity suite, see the [Community Validation Suite](validation.md).

!!! info "Hardware Disclosure"
    - **GTX 1080 Ti (`sm_61`, 28 SMs, 11.71 GB VRAM):** Primary formally validated release GPU (`strict` FP `gpu-validated`, `46` validated explicit rows / `59` census values in `v3.1.0`, 100% natively measured `[M]`).
    - **RTX 5090 (`sm_120`, 170 SMs, 33.66 GB VRAM):** Release-validated (`SWG_VALIDATED_CUDA_ARCHS` = `61;120`): **all `59/59` `gpu-validated` values are natively measured `[M]`** (including the `v2.0.0` hero card in §0, `v2.2.0` Exact 4-Wave WRT/XNL in §2, and the `v2.4.0` `29/29`-deck post-flip release proof & dual-arch timings in §2b at `ea4f9f6`). Historical single-run & `12×`/inverse rows in §1–§2 explicitly tagged `82e536b` come from the earlier development validation build (`strict` FP, `0` bit diffs, `0` spills).

---

## 0. Fill the GPU: Peak Batch Parallelism vs Serial SWAN 41.51 `[M]`

![SWAN_GPU hero benchmark: VRAM-saturated batch parallelism vs serial SWAN 41.51](assets/charts/hero_vram_batch_scaling.svg)

- **`1,079.2×` batched throughput vs serial SWAN 41.51** on one **RTX 5090** (`sm_120`, 32 GB, release-validated) solving
  `B=1024` independent copies of `haringvliet01` at once at `78.6 %` of the card's VRAM (`48.6×` for a single run, `B=1`:
  a `22.2×` batch gain); pushed to **`B=1146` = `82.9 %` of VRAM** it still gives `780.2×` (`queue/cta`, after
  `graph/hybrid` was refused at admission for its arena budget).
- **`96.5×` aggregate throughput vs serial SWAN 41.51** on one **GTX 1080 Ti** (`sm_61`, 11 GiB, release-validated) at
  **`B=396` = `87.7 %` of the card's VRAM** (`23.3×` for a single run, `B=1`); peak and VRAM-saturated batch coincide.
- **`0` CRC mismatches across `4,100` CRC-verified batched copies** (`907` on `sm_61`, `3,193` on `sm_120`; the final
  timed repeat at each batch size is CRC-checked, out of `9,107` timed batched solves = `2,721` + `6,386`): every
  verified copy ends with the final-AC2 CRC-32 of the CUDA lockstep run that matched the pristine serial SWAN 41.51
  savepoint after all `72` sweeps (`0` bit diffs), checked natively on each card.
- Speedup = serial wall on one CPU core of the same host (full run incl. I/O) / (GPU solve wall / `B`). Each card is
  compared against serial SWAN 41.51 on its own host: `sm_61` against the pinned build (sha256 `bbd804459840…`, `21.4 s`),
  `sm_120` against a cross-host attested build of the same tarball and patches (sha256 `013bcd2ff679…`, `53/53` outputs
  byte-identical to the pinned build, `24.7 s`, timed on a loaded shared host). Receipts sha256 `b6e8837d8919…` (`sm_61`)
  and `c1d7728265d7…` (`sm_120`). Single-run and
  operational end-to-end speedups are reported separately below — **the main GPU gains come from larger grids and from
  filling the card with batched work** (see the [Scaling & Batch Planning Guide](#scaling-batch-planning)).

## Scaling & Batch Planning Guide {#scaling-batch-planning}

**A GPU is fast when it is full.** One small SWAN run cannot keep thousands of GPU cores busy: the Gauss–Seidel sweeps
expose only a few hundred independent grid points per wavefront. The large speedups come from **giving the GPU more
independent work at once** — larger grids and, above all, **many cases solved in one batch** — until the streaming
multiprocessors are saturated and VRAM is the limit.

Measured `[M]` on a GTX 1080 Ti (`sm_61`, 11 GiB) with `haringvliet01` (full GEN3 physics, `18` iterations), every batch
member bit-checked against the serial-verified state (receipt `tools/bench_hero_vram.py`):

| B | executor | GPU solve wall | per case | cases / s | speedup vs serial | VRAM (process peak) | CRC = reference |
|---:|---|---:|---:|---:|---:|---:|---:|
| `1` | `graph/hybrid` | `0.92 s` | `918 ms` | `1.09` | **`23.3×`** | `198 MiB` (`1.8 %`) | `1/1` |
| `2` | `graph/hybrid` | `1.04 s` | `521 ms` | `1.92` | **`41.1×`** | `222 MiB` (`2.0 %`) | `2/2` |
| `4` | `graph/hybrid` | `1.61 s` | `402 ms` | `2.49` | **`53.3×`** | `272 MiB` (`2.4 %`) | `4/4` |
| `8` | `graph/hybrid` | `2.32 s` | `290 ms` | `3.44` | **`73.7×`** | `370 MiB` (`3.3 %`) | `8/8` |
| `16` | `graph/hybrid` | `4.23 s` | `264 ms` | `3.79` | **`81.1×`** | `566 MiB` (`5.0 %`) | `16/16` |
| `32` | `graph/hybrid` | `7.54 s` | `236 ms` | `4.24` | **`90.8×`** | `958 MiB` (`8.5 %`) | `32/32` |
| `64` | `graph/hybrid` | `14.53 s` | `227 ms` | `4.41` | **`94.3×`** | `1,742 MiB` (`15.5 %`) | `64/64` |
| `128` | `graph/hybrid` | `28.65 s` | `224 ms` | `4.47` | **`95.7×`** | `3,312 MiB` (`29.4 %`) | `128/128` |
| `256` | `graph/hybrid` | `56.98 s` | `223 ms` | `4.49` | **`96.2×`** | `6,452 MiB` (`57.3 %`) | `256/256` |
| `396` | `graph/hybrid` | `87.87 s` | `222 ms` | `4.51` | **`96.5×`** | `9,884 MiB` (`87.7 %`) | `396/396` |

<sub>Serial reference: pinned pristine SWAN 41.51 (`gfortran -O`, sha256 `bbd804459840…`) on one core of the same host, `21.41 s` per full run (1-min load average `2.0` before / `1.7` after). Peak throughput and VRAM saturation coincide at `B=396` (`87.7 %`; no executor fallback). Receipt sha256 `b6e8837d8919…` (clean source commit `5d4c6b3`, GPU idle under the held lock).</sub>

The same deck on an RTX 5090 (`sm_120`, 32 GB, 170 SMs), checked natively against the serial savepoints:

| B | executor | GPU solve wall | per case | cases / s | speedup vs serial | VRAM (process peak) | CRC = reference |
|---:|---|---:|---:|---:|---:|---:|---:|
| `1` | `graph/hybrid` | `0.51 s` | `508 ms` | `1.97` | **`48.6×`** | `556 MiB` (`1.7 %`) | `1/1` |
| `2` | `graph/hybrid` | `0.42 s` | `209 ms` | `4.78` | **`118.0×`** | `580 MiB` (`1.8 %`) | `2/2` |
| `4` | `graph/hybrid` | `0.47 s` | `118 ms` | `8.45` | **`208.6×`** | `630 MiB` (`1.9 %`) | `4/4` |
| `8` | `graph/hybrid` | `0.88 s` | `109 ms` | `9.14` | **`225.7×`** | `728 MiB` (`2.2 %`) | `8/8` |
| `16` | `graph/hybrid` | `0.98 s` | `61 ms` | `16.38` | **`404.4×`** | `924 MiB` (`2.8 %`) | `16/16` |
| `32` | `graph/hybrid` | `1.26 s` | `39 ms` | `25.48` | **`629.1×`** | `1,316 MiB` (`4.0 %`) | `32/32` |
| `64` | `graph/hybrid` | `2.05 s` | `32 ms` | `31.17` | **`769.6×`** | `2,100 MiB` (`6.4 %`) | `64/64` |
| `128` | `graph/hybrid` | `3.53 s` | `28 ms` | `36.30` | **`896.3×`** | `3,670 MiB` (`11.3 %`) | `128/128` |
| `256` | `graph/hybrid` | `6.35 s` | `25 ms` | `40.30` | **`995.2×`** | `6,810 MiB` (`20.9 %`) | `256/256` |
| `512` | `graph/hybrid` | `11.97 s` | `23 ms` | `42.78` | **`1056.4×`** | `13,086 MiB` (`40.1 %`) | `512/512` |
| `1024` | `graph/hybrid` | `23.43 s` | `23 ms` | `43.70` | **`1079.2×`** | `25,642 MiB` (`78.6 %`) | `1024/1024` |
| `1146` | `queue/cta` | `36.27 s` | `32 ms` | `31.59` | **`780.2×`** | `27,028 MiB` (`82.9 %`) | `1146/1146` |

<sub>Serial reference: pristine SWAN 41.51 built on that host from the same tarball and patches (sha256 `013bcd2ff679…`; a different ELF hash than the pin because of the toolchain prefix, `53/53` outputs byte-identical to the pinned build) on one core, `24.694 s` per full run, timed while the shared host was loaded (1-min load average `21.2` before / `28.2` after on 32 threads), so the `sm_120` speedups may be somewhat higher than against a quiet-host serial run. Last row: `graph/hybrid` was refused at admission (arena `29.48 GB` above its `28.24 GB` budget), `queue/cta` admits the larger batch at lower per-case speed. Receipt sha256 `c1d7728265d7…` (clean source commit `26d7b52`, GPU idle under the held lock; `26d7b52` differs from `5d4c6b3` only in the receipt tool's GPU-process name parsing).</sub>

How to plan a workload:

1. **Batch cases that share a grid.** Forcing, boundary, water-level, bathymetry or friction variants of one basin go into
   one batch (`swg-serve` `run_stage21`/`run_p4`, `FullPhysEngine` for inverse loops). Each case keeps its own state; grid
   tables are shared.
2. **Size the batch from VRAM.** Measure B=1 and B=2 once (VRAM grows linearly per case), then
   `B_max ≈ (0.85 × VRAM_total − fixed) / per_case`. Here: `≈ 24.5 MiB` per case → `B = 396` fills
   `88 %` of an 11 GiB GTX 1080 Ti and `B = 1146` fills `83 %` of a 32 GB RTX 5090.
3. **Expect throughput, not latency.** A batch of `B` takes longer than one case; cases per second rise until the SMs
   saturate (here the gain flattens near `B = 128`). Bigger cards (more SMs) and bigger grids keep scaling further.
4. **Keep one process alive.** A persistent `swg-serve` session amortizes start-up, table builds and file I/O across
   hours/variants; many short CLI runs re-pay them every time.
5. **Small grids saturate early, large grids late.** A `5k`-point basin needs `B ≥ 64` to fill a 28-SM GTX 1080 Ti; a
   `50k`-point basin fills it at a much smaller `B`; a 170-SM RTX 5090 needs roughly 6× more parallel work than the 1080 Ti `[I]`.
6. **Stay fail-closed.** Every member of a batch passes the same admission as a single run: options that are not
   `gpu-validated` fall back to SWAN's Fortran solver (or refuse with `SWG_FALLBACK=none`), never approximated.

---

## 1. Single-Run Speedup (Real Coastal Basins & Canonical SWAN 41.51)

![SWAN_GPU Single-Run Speedup](assets/charts/speedup_single_run.svg)

### Real Tenerife Operational Basins (Full End-to-End Process Wall Time)

End-to-end process timings compare full `swan.exe` vs full `swangpu` wall-clock execution (including Fortran input parsing, grid/boundary setup, GPU solve, and `.mat`/`.spec`/`PRINT` output writing):

| Case | Grid & Iterations | Serial SWAN 41.51 | GTX 1080 Ti (`sm_61`) | End-to-End Speedup | Output Parity |
|---|---|---:|---:|---:|---|
| **TNF-MART-5** (JONSWAP)\* | `204×223` UTM, 9 iters | `64.40 s` | **`2.24 s`** | **`28.71×`** | Byte-identical `.mat`+`PRINT` (`max \|ΔHs\| = 0.0 m`) |
| **TNF-MART-5** (Madsen `VARFR`)\*+ | `204×223` UTM, 9 iters | `61.05 s` | **`2.20 s`** | **`27.74×`** | Byte-identical `.mat`+`PRINT` (`max \|ΔHs\| = 0.0 m`) |
| **TNF-MART-5** (Collins `VARFR`)\*+ | `204×223` UTM, 8 iters | `52.26 s` | **`1.94 s`** | **`26.97×`** | Byte-identical `.mat`+`PRINT` (`max \|ΔHs\| = 0.0 m`) |
| **TNF-LASA-5** (Las Américas)\* | `221×377` UTM, 5 iters | `40.86 s` | **`2.23 s`** | **`18.31×`** | Byte-identical `.mat`+`PRINT` (`max \|ΔHs\| = 0.0 m`) |
| **Tenerife Parent (`h01` verbatim)** | `291×195` sph CCM, 5 iters | `36.65 s` | **`2.15 s`** | **`17.08×`** | Byte-identical `parent.mat` + `takeoffs.spec` + `PRINT` |
| **TNF-MEDA-10** (El Médano)\* | `351×350` UTM, 3 iters | `31.72 s` | **`2.44 s`** | **`13.01×`** | Byte-identical `.mat`+`PRINT` (`max \|ΔHs\| = 0.0 m`) |

<sub>\* 6 real Tenerife runs spanning 4 coastal basins (`h01` parent + `TNF-MART-5` ×3 friction models + `TNF-LASA-5` + `TNF-MEDA-10`). The 5 child-run timings were measured at commit `40fe94f` on diagnostic copies with `DISSURF` omitted from `BLOCK` (that output combination was not yet admitted then; `h01` parent ran verbatim with zero edits, verifying `.mat`, `.spec`, and `PRINT`; child runs verified `.mat` and `PRINT`). In `v2.0.0` the verbatim release decks including `DISSURF` run on the strict `sm_61` release build with `0 / 3,138,359` float diffs vs serial SWAN 41.51; their end-to-end timings were not re-measured `[U]`. + Madsen (`IBOT=3`) and Collins (`IBOT=2`) spatially variable friction (`VARFR=1`) ran at `40fe94f` on the validation build (`SWG_ADMIT=implemented`, `0` bit diffs); all three rows have since been promoted and are `gpu-validated` (`strict`, `sm_61` and `sm_120`) among the `34` explicit `features.yaml` rows of `v2.0.0`.</sub>

### Canonical Full-Physics Kernel (`B=1`, Strict FP)

Standalone `m1pos_bench` strict-FP solve times vs pristine serial SWAN 41.51 (`GTX 1080 Ti` official paired `N=10` AB/BA idle-GPU gate `33c926b`; `RTX 5090` pre-seal dev `82e536b`):

| Benchmark | Active Points & Bins | Serial SWAN 41.51 | GTX 1080 Ti (`sm_61`) | RTX 5090 (`sm_120` dev) | Exact AC2 CRC-32 |
|---|---|---:|---:|---:|---|
| **Canairy Parent** (`NoDia`) | `47,981` pts, `36×31`, 4 iters | `28.645 s` | **`0.616 s` (`46.5×`)** | **`0.258 s` (`111.1×`)** | `b5c34653` (0 diffs) |
| **Canairy Nest** (`NoDia`) | `49,482` pts, `36×31`, 4 iters | `30.928 s` | **`0.704 s` (`43.9×`)** | **`0.287 s` (`107.7×`)** | `5c8229b7` (0 diffs) |
| **Haringvliet01** (full DIA) | `5,165` pts, `36×32`, 18 iters | `20.794 s` | **`0.915 s` (`22.7×`)** | **`0.407 s` (`51.1×`)** | `d1817753` (0 diffs) |

---

## 2. GPU Generation Scaling, Operational 12× Nesting & Batched Inverse Throughput

![SWAN_GPU Generation Scaling: GTX 1080 Ti vs RTX 5090](assets/charts/gpu_generation_scaling.svg)

![SWAN_GPU Batched Inverse Bathymetry Throughput](assets/charts/inverse_bathymetry_throughput.svg)

![SWAN_GPU Operational 12x Nesting & Batched Throughput Overview](assets/charts/throughput_batched.svg)

| Workload | Cases | Serial Equiv. `[I]` | GTX 1080 Ti (`sm_61` release) | RTX 5090 (`sm_120` pre-promo\*) | Parity Scope & Memory |
|---|---:|---:|---:|---:|---|
| **Operational 12× Nesting (`swg-serve`)** | `24` (`12` pairs) | `714.9 s` (`12×` pair; `145.3 s` 16-MPI) | **`11.05 s`** (`460 ms/solve`, **`64.7×` `[I]`**) | **`3.54 s`** (`147 ms/solve`, **`202.2×` `[I]`**, `3.12×` cross-host) | `24/24` MAT-5s vs serial (`0 / 12.89M` diffs), `6.92 GB` VRAM, allocs `13/13/13` |
| **Canairy Parent `B=64` (kernel, `64×` 1-forcing)** | `64` | `1,833.3 s` (`64×` `B=1`) | — | **`1.804 s`** (**`28.2 ms/case`**, **`1,016×` `[I]`**) | Kernel-only `64×` repeat forcing (`64/64` CRC `b5c34653`), `14.24 GB` arena |
| **Canairy Parent `B=8` (kernel, 8 distinct winds)** | `8` | `229.2 s` (`8×` `B=1`) | **`3.238 s`** (`405 ms/case`, **`70.8×` `[I]`**) | **`0.709 s`** (`89 ms/case`, **`323×` `[I]`**) | `sm_61`: `0` diffs vs ref GPU (`8/8` unique CRCs); `sm_120`: `8/8` unique CRCs |
| **Haringvliet01 `B=8` (kernel, 8 distinct winds, DIA)** | `8` | `166.4 s` (`8×` `B=1`) | **`2.431 s`** (`304 ms/case`, **`68.4×` `[I]`**) | **`0.932 s`** (`116 ms/case`, **`178×` `[I]`**) | `sm_61`: `0` diffs vs ref GPU (`8/8` unique CRCs); `sm_120`: `8/8` unique CRCs |
| **Inverse `FIX-WD-5 B=64`** (full workflow) | `64` beds | `453.0 s` (`64×` `B=1`) | **`18.01 s`** (`10.72 s` cold, `25.2×` `[I]`) | **`5.79 s`** (`2.15 s` cold, **`78.2×` `[I]`** wall / `210×` cold) | `0/30` anchor diffs vs serial (`11.55M` words), `11` ROI (`3 ms`), base cold finalist vs serial (`2/2` warm==cold), `0.85 GB` VRAM delta |
| **Inverse `TNF-MART-5 B=100`** (full workflow) | `100` beds (`45.5k` pts) | `6,627.2 s` (`100×` `B=1`) | **`134.47 s`** (`92.16 s` cold, `49.3×` `[I]`) | **`42.62 s`** (`18.67 s` cold, **`155.5×` `[I]`** wall / `355×` cold) | `0/30` anchor diffs vs serial (`102.63M` words), `11` ROI (`19 ms`), base cold finalist vs serial (`2/2` warm==cold), `4.05 GB` VRAM delta |

<sub>\* RTX 5090 (`sm_120`, 33.7 GB) operational `12×` nesting (`3.535 s`), `tenerife5` hosted `swangpu` (`5/5` bit-exact hotfiles) and separate persistent `swg-serve` warm solve-only latency (`48.9×–164.0×` vs local host serial), `FIX-WD-5 B=64` (`5.79 s`), and `TNF-MART-5 B=100` (`42.62 s`) measurements come from the development validation build (`strict` FP, `0` spills, `0` PTX) incorporating the `3→1` host-RAM AC2 copy and wave-sizing optimizations; they were taken before the `v2.0.0` `sm_120` release promotion and not re-measured on the release build `[U]`. Ratios marked `[I]` divide a multi-case serial equivalent (`B×` single-case serial) by measured GPU time; cross-host ratios compare distinct hosts/builds.</sub>

### Operational P4 `12× Parent → Nest` Time Breakdown (`11.05 s` `sm_61` release vs `3.54 s` `sm_120` pre-promo\*)

Inside persistent `swg-serve` (`graph/hybrid`, `parent_tile=12`, `nest_tile=12`, `6.923 GB` VRAM, `device_allocs` constant `13/13/13`; `11.046 s` GTX 1080 Ti total from `benchmarks.json` vs `3.535 s` RTX 5090 receipted phase breakdown = `3.12×` cross-host GPU speedup):

| Phase | RTX 5090 (`sm_120` pre-promo\*) | Share of Wall |
|---|---:|---:|
| **12× Parent GPU solve** | **`0.991 s`** | `28.0%` |
| **12× Parent post-processing + device `NESTOUT`/`BOUNDNEST1`** | **`0.637 s`** | `18.0%` |
| **12× Nest GPU solve** | **`1.287 s`** | `36.4%` |
| **12× Nest `swanout1`-exact GPU ROI extraction** | **`0.610 s`** | `17.3%` |
| **24 MAT-5 atomic disk writes** | **`0.011 s`** | `0.3%` |
| **Total timed wall (`<= 15.0 s` target)** | **`3.535 s`** (**`202.2×` `[I]`** vs `714.88 s`) | **`100%`** (`11.046 s` / `64.7×` `[I]` on `sm_61` release) |

### Exact Nonlinear 4-Wave Physics (`S_nl4` / WRT / XNL, `v2.2.0`) {#exact-4wave-xnl}

![SWAN_GPU Exact Nonlinear 4-Wave Physics Benchmark](assets/charts/xnl_4wave_speedup.svg)

`v2.2.0` promotes SWAN 41.51's exact Webb–Resio–Tracy four-wave quadruplet modes (`IQUAD=51` deep, `IQUAD=52` `DSCALE`, `IQUAD=53` finite-depth exact) to `gpu-validated` (`strict` FP, `sm_61` + `sm_120`), combining a zero-global-scratch **2-Ring SMEM kernel** (`914,472 B/pt` = `893.0 KiB/pt → 0 B/pt`, `8.52 GiB` saved on `10k` pts, `13.5 KiB` SMEM, `64` registers, `0` spills) with **pre-sweep whole-grid hoisting** (`<= 4` passes/iteration) fused directly into `M1-POS` (`kSmemMemnl4`, `0` loop allocations):

| Benchmark (`MSC=31 × MDC=36`, `IQUAD=51`, Paired ABBA) | Own-Host Serial SWAN 41.51 `[M]` | GTX 1080 Ti `sm_61` `[M]` | RTX 5090 `sm_120` `[M]` | Parity / Verification (by Comparator) |
|---|---:|---:|---:|---|
| **Standalone `XNL` (`N=10,000` pts)** | `53.99 ms` (`sm_61` host) / `27.67 ms` median (`26.63–34.20 ms` range, `sm_120` host) | **`36.41 µs/pt` (`1,483×` per-point vs serial · `21.1×` vs legacy CUDA; `d9b3139`: `36.21 µs/pt`)** | **`3.537 µs/pt` (`7,823×` per-point vs median serial · `7,530×` vs fastest trial · `33.1×` vs legacy CUDA · `282.7k pts/s`)** | **`0 / 11,880` Fortran `.o` oracle** + **`0 / 66,240` CUDA-vs-CPU** (both cards) |
| **Standalone `XNL` Steady-State (`N=100,000` pts)** | `27.67 ms/pt` median (`26.63–34.20 ms/pt`, `sm_120` host) | — | **`4.832 µs/pt` (10-trial median, range `3.617–5.204 µs/pt`, E2 `3.586 µs/pt` · `5,726×` per-point vs serial · `34.0×` vs legacy CUDA · `206.9k pts/s`)** | **`0` diffs vs legacy CUDA** (E2 `IQ51/52/53`: `3.586 / 3.618 / 4.367 µs/pt`) |
| **2D `100×100` E2E (`pure_iter` vs legacy GPU: `legacy-s2` → `hoist-s2` → `hoist-m1pos`)** | — | **`15.44 s → 2.065 s (7.48×) → 0.396 s/iter (38.96× per pure_iter; d9b3139: 39.41×)`** | **`3.28 s → 458.8 ms (7.14×) → 65.86 ms/iter (49.75× per pure_iter)`** | **`0 / 11,161,116` CUDA-arm bins** (`hoist-m1pos`/`hoist-s2` vs `legacy-s2`, `0` allocs, both cards) |
| **Non-XNL DIA Control (`Haringvliet01`, `IQUAD=2`)** | — | **`+0.07%` (`0.9856 s` vs `0.9849 s` external baseline)** | **`+0.40%` (`0.4165 s` vs `0.4149 s` external baseline)** | **`72/72` sweeps vs Fortran, `0` diffs** (`sm_61` & `sm_120`) |

<sub>Source data: [`docs/site/data/xnl_crown.json`](data/xnl_crown.json). Speed units: `1,483×`–`7,823×` is per-point vs own-host serial SWAN (`7,530×` against the fastest `26.63 ms/pt` serial trial on `sm_120` host), and `39×`–`50×` (`38.96×`/`39.41×` on `sm_61`, `49.75×` on `sm_120`) is per `pure_iter` vs legacy GPU S2. Own-host pristine serial `gfortran -O` references (`12` trials `[M]`): `sm_61` host `IQUAD=51` `53.99 ms/pt`, `IQUAD=52` (`d=15 m`) `53.15 ms/pt`, `IQUAD=53` (`d=10 m`) `55.18 ms/pt` (`sm_61` `d9b3139` receipt: `36.21 µs/pt` standalone, `39.41×` 2D `pure_iter`); `sm_120` host `IQUAD=51` `27.67 ms/pt` median (`26.63–34.20 ms/pt` range), `IQUAD=52` `26.26 ms/pt`, `IQUAD=53` `29.79 ms/pt` (attested oracle `013bcd2ff679…`, `56/56` cross-host byte-identical to `bbd804459840…`). Both `sm_61` and `sm_120` pass `4/4` DSO release audits (`64` XNL regs, `0` spills, `0 B` local memory, `0` PTX) and `0/0/0` `compute-sanitizer`; `sm_120` additionally verifies `88,016 B` (`86 KiB`, `msc=56, mdc=108`) opt-in shared memory (`0` bit diffs).</sub>

### `v2.4.0` Dual-Architecture Benchmarks (`sm_61` & `sm_120` `[M]`): `GEN3 KOMEN`, Unstructured `OPTG=5`, `S2` Obstacles/Diffraction, Hosted `IQUAD=51` & `P3` {#v24-dual-arch-benchmarks}

We report **every** validated slice honestly across both GTX 1080 Ti (`sm_61`) and RTX 5090 (`sm_120`, commit `ea4f9f6`, receipt `b23a5191d0cf…`), including slices where GPU acceleration is modest or slower than a single CPU core on small grids at `B=1` (correctness/parity GPU paths):

| Workload / Slice (`0` Bit Diffs vs Own-Host Serial) | Grid & Physics | GTX 1080 Ti `sm_61` `[M]` | RTX 5090 `sm_120` `[M]` | Honest Interpretation |
|---|---|---|---|---|
| **`M1-POS GEN3 KOMEN`** (`haringvliet01`, `GEN3 KOMEN DRAG WU`) | `99×89` Cart, `5.2k` wet pts, full DIA | **`1.341 s`** wall (`0.990 s` solve) vs `21.030 s` serial = **`15.69×` wall (`21.2×` solve, `0.996×` vs `WESTH`)** | **`0.889 s`** wall (`0.422 s` solve) vs `15.326 s` serial = **`17.24×` wall (`36.30×` solve)** (vs `WESTH` `0.951 s` / `0.427 s` = `16.82×` / `37.45×`) | Full `M1-POS` fast-path speed; `0%` `WESTH` SASS instruction regression. |
| **`OPTG=5` Unstructured** (`f32harin`, TU Delft Haringvliet mesh) | `5,961` verts (`5,798` active), `11,489` cells, `mean_level_width=15.64` | **`33.68 s`** hosted CUDA vs `31.44 s` serial = **`0.93×`** | **`10.241 s`** hosted CUDA (`9.744 s` solve) vs `24.105 s` serial = **`2.35×` wall (`2.47×` solve)** | **Slower on `sm_61` at `B=1`** (`mean_level_width 15.6 < 28` SMs); **`2.35×` faster on `sm_120`**. Larger meshes expose wider wavefronts. |
| **`S2` Obstacles & Diffraction** (`v23_obs_trans_refl_sordup`, `v23_obs_diffr_harbor` + `100×100` forced twins) | Pinned (`1,813` pts) & `100×100` (`10k` pts, `N=6`/`N=10`) | **`0.34–1.02×` wall** (`0.86–1.07×` per-iter) | **`1.05–1.06×` wall (`1.26–1.32×` per-iter)** on `100×100` `N=6`; **`0.50–0.53×`** on small pinned decks | **Correctness/parity GPU path**, not faster than 1 serial core on small/medium grids. |
| **Full-Run Hosted `IQUAD=51` Exact 4-Wave** (`21×21 × 31×36`, forced `N=6`) | `441` pts, `31×36` bins, full `swangpu` end-to-end | **`0.40 s`** GPU vs `168.9 s` serial = **`420×` wall (`891×` per-iter)** | **`0.407 s`** GPU vs `52.32 s` serial = **`128.64×` wall (`656.3×` per-iter)** | Massive end-to-end speedup even on tiny `21×21` grids. |
| **`P3` `10^6`-Point Grid** (`1000×1000`, `36×32` bins, forced `N=2`) | `1,000,000` pts | Serial **`652 s` (`4.83 GB` / `4.50 GiB`, `4,713,528 KiB` RSS) `[M]`**; hosted GPU **`[U]`** | **`[U]`** (not run) | Hosted GPU host-RAM ramp (`16.7 KB/pt` → `~16.8 GB` / `15.67 GiB` `[I]`) exceeded the `12 GiB` lane RAM guard (+ `4 GiB` free-RAM margin) on the `31 GB` dev host (`scripts/bench_p1_s2_xnl.py`). |

<sub>Receipts: `sm_61` `S2`, hosted `IQUAD=51`, and `P3` measured via `scripts/bench_p1_s2_xnl.py` (`p1_speed_audit_sm61.json`, sha256 `afc7028a4946…`, pinned serial `bbd804459840…`); `sm_61` `GEN3 KOMEN` via `scripts/gate_v24_komen_promo.sh` and `OPTG=5` `f32harin` via `scripts/gate_v24_unstruct_promo.sh`; `sm_120` measured natively on RTX 5090 (CUDA 13.1, commit `ea4f9f6`, receipt `v24_sm120_proof_summary.json`, sha256 `b23a5191d0cf…`, attested own-host serial `013bcd2ff679…`, `118/118` cross-host byte-exact). Every `S2`, `OPTG=5`, `KOMEN`, and hosted `IQUAD=51` timing run verified `0` IEEE-754 bit differences vs serial SWAN 41.51.</sub>

### `v3.1.0` Differentiable SWAN (`libswg_adjoint.so`) Dual-Card Benchmarks (`sm_61` & `sm_120` `[M]`) {#v30-differentiable-benchmarks}

Paired AB/BA idle-GPU reverse-mode overhead (`backward / untaped forward`, `10` pairs/case, Revolve `c=8`, persistent `SwgAdjEngine` + persistent ready-queue backward collapsing `24,252 -> 483` launches and `27.58 -> 13.98 GB` D2D on `haringvliet01 B=8`, `0` register spills, `0` solve-loop allocations, `0` replay diffs; `sm_61` commit `2c18bde5dbda`, `sm_120` commit `785764eb32eb`):

| Deck (`G=1`, `c=8` Revolve) | Mode & `K` | `B` | GTX 1080 Ti `sm_61` C / Py `[M]` | RTX 5090 `sm_120` C / Py `[M]` | Internal `s2_cuda` (`sm_61` / `sm_120`) | Status |
|---|---|---:|---:|---:|---:|---|
| **`m1b_surf`** | `discrete`, `K=15` | `1` / `8` | **`3.18×` / `2.12×`** (`taped 1.001×`) | **`3.20×` / `3.28×`** (`taped 0.995–1.000×`) | `3.20×/2.13×` / `3.18×/3.42×` | Verified |
| **`m1b_roi_surfspot_a`** | `dia_implicit` (`r=0.50`), `K=15` | `1` / `8` | **`3.38×` / `2.31×`** (`taped 1.000–1.001×`) | **`3.54×` / `3.73×`** (`Py 3.54/3.72×`, `taped 0.998–1.002×`) | `3.38×/2.32×` / `3.55×/3.83×` | Verified |
| **`haringvliet01`** *(exp.)* | `dia_implicit` (`r=0.50`), `K=18` | `1` / `8` | **`6.07×` / `6.27×`** (`taped 1.001–1.003×`) | **`6.29×` / `5.93×`** (`Py 6.28/5.92×`, `taped 0.991–1.000×`)\* | `6.10×/6.37×` / `6.35×/6.76×` | **Experimental** |

<sub>\* Honest `G6` harness & denominator disclosure (`v3.1.0`): on **`sm_61`**, **`6/6` rows PASS (`g6_capi_sm61.json` `passed: true`)** with all C/Py untaped forwards within `0.999×–1.015×` of `s2_cuda`. On **`sm_120`**, all `6/6` rows sit `<= 6.76×` (well below `ADR-0009`'s `8.0×` ceiling): `haringvliet01 B=8` reverse wall drops `4,024.5 -> 3,214.6 ms` (`-20.1%`, `8.32× -> 6.76×` `s2_cuda`, `5.93×` C / `5.92×` Py) and C untaped forward drops `868.2 -> 542.9 ms` (`-37.5%`, narrowing the C-vs-`s2` gap from `+384.8 ms` to `+66.7 ms` vs `476.2 ms` `s2_cuda` — eliminating `82.7%` of the gap). Under `v3.1.0`'s tightened `6.5× / 1.05×` harness gate, `5/6` rows pass on `sm_120` while experimental `haringvliet01 B=8` reads `6.76×` `s2_cuda` & `1.140×` C untaped (`1.142×` Py), setting top-level `g6_capi_sm120.json` `passed: false`. `haringvliet01` stays classified as **experimental** (`PHILIM` non-smoothness).</sub>

In a **synthetic twin experiment** (noise-free SWAN observations, 16-parameter hidden reef on **GTX 1080 Ti `sm_61` `[M]`**, re-verified with `v3.1.0` `r=0.50`; `sm_120` `[U]`; `G5-lite`, `3` starts × `2` reefs), adjoint L-BFGS reduces seabed depth RMSE by **`92.2%–96.3%`** and held-out $H_s$ RMSE by **`88.6%–96.5%`** with **`0.0` cell crest error** (`6/6` starts pass; `0` bit diffs on cold-verified finalists vs pristine serial SWAN 41.51) versus **`0/3`** starts passing per deck for **equal forward-evaluation** finite differences (adjoint also ran `15–21` backward passes and took `2.26×–3.09×` longer wall time on `N_p=16`). See [Differentiable SWAN](differentiable-swan.md) for full card/host-scoped `G1–G6`, `thresh_r`/`thresh_shift`, `VARWI`/`LTA`, and dual-card `B4` receipts.

### `v2.1.0+` SMEM-Resident `DISSURF` & Batched `swg-serve` v4 Serving {#v21-serving-improvements}

- **Timed 16-hour multi-depth `with_dissurf` GPU regression (`sm_61`, GTX 1080 Ti `[M]`):** Auto-tiled `swg-serve` v4 (`heterogeneous_wlev: true`, SMEM-resident `dsxs_fast`) completes in **`8.94 s` (`558.8 ms/hour`)** — **`5.82×` faster** than 4-stream generic `ADDDIS` (`52.00 s`) and **`11.35×` faster** than 1-stream generic `ADDDIS` (`101.48 s`) — with **`0` MAT CRC mismatches against the generic GPU `B=1` baseline**. *(RTX 5090 `sm_120` `v2.1` timings are not yet archived in public benchmarks `[U]`.)*
- **Independent serial oracle fidelity (`sm_61` `[M]`):** Separately, the `v4` oracle gate (`197/197` checks PASS) verified **`0` IEEE-754 bit differences** against pinned serial SWAN 41.51 (`bbd804459840…`) across **`63` raw-state C1 checks** (`AC2`, `JDSXS`, `JDISS`, `JLEAK`, `QB`) plus **`21` separate MAT-5 checks** (`65,024,310` floats, including CPU cases).
- **Parent `POINTS` + `SPECOUT SPEC2D` GPU stream validation (`sm_61` `[M]`):** Stream-ordered GPU extraction matched pristine serial SWAN 41.51 (`VaDens`, `INRHOG=0`, `OFAC=1`) with **`0 / 3,670,830` SPECOUT byte differences** and **`0 / 3,404,700` MAT bit differences** on 12-hour `ABS` (`AFREQ`) validation, plus **`0` byte differences** on separate 2-hour `REL` (`RFREQ`) validation.
- See [Inverse & Nesting (`swg-serve` v4)](inverse-and-nesting.md#swg-serve-v4-heterogeneous-batching), [Architecture (`dsxs_fast`)](architecture.md#3-zero-spill-shared-memory-phase-engine-km1modefast), and [`CHANGELOG.md`](https://github.com/science-to-gpu/swan_gpu/blob/main/CHANGELOG.md) for full protocol and kernel details.

---

## 3. Bit-Exact Fidelity Scorecard {#bit-exact-fidelity}

![SWAN_GPU Bit-Exact Fidelity Scorecard](assets/charts/fidelity_scorecard.svg)

Why is SWAN_GPU able to match serial SWAN 41.51 down to the last bit on strict-FP paths?

1. **Exact serial read versions:** Our wavefront / ready-queue scheduler guarantees every grid point reads the exact same neighbor values `(AC2, JHS)` that serial SWAN's 4-sweep Gauss–Seidel loop reads.
2. **Exact operation order & no FMA contraction:** Strict builds compile CUDA kernels with `--fmad=false` and explicit rounding primitives, matching `gfortran -O` (which emits zero FMA instructions in the reference oracle).
3. **Bit-exact elementary math (`src/math/strict.h`):** Device transcendental functions match the pinned reference `libm` across the full input domain (`0` diffs across billions of tested values; `0` ULP across `146/146` special-physics CUDA tests).
4. **No silent relaxed-precision mode in `v3.1.0`:** Experimental `prod` FP optimizations achieved `< 1.15×` gain over our already-optimized `strict` kernels (`1.06×–1.14×` on `sm_61`/`sm_120`), because optimized strict kernels are latency/dependency-bound rather than transcendental-bound. Therefore, `prod` is explicitly parked behind the fail-closed admission cap (`kValidatedCap`), and `v3.1.0` ships **100% strict bit-exact FP**.

For committed-evidence answers on FP32-vs-FP64 sensitivity (`haringvliet01` `serial32` vs `ref64`), convergence threshold vs iteration-cap stopping, and DCTA/LTA/SPB triad scope, see the [FP32 vs FP64, Convergence & Triads FAQ](validation.md#precision-convergence-triads-faq).

---

## 4. VRAM Footprint & Zero-Allocation Profile

![SWAN_GPU VRAM Budget and Architecture](assets/charts/vram_and_architecture.svg)

| Profile / Workload | Active Points | Measured Peak VRAM | Notes |
|---|---:|---:|---|
| `FIX-WD-5` (`B=1`, `36×31`) | `5,112` | **`0.052 GB`** (`51.9 MB`) | Bit-exact hotfile vs serial (`0.62 s` vs `7.08 s`) |
| `TNF-MART-5` (`B=1`, `36×31`) | `45,582` | **`0.461 GB`** (`461.3 MB`) | Bit-exact hotfile vs serial (`2.09 s` vs `66.27 s`) |
| `TNF-LASA-5` (`B=1`, `36×31`) | `83,232` | **`0.532 GB`** (`532.3 MB`) | Bit-exact hotfile vs serial (`2.97 s` vs `124.61 s`) |
| `TNF-MEDA-10` (`B=1`, `36×31`) | `122,850` | **`0.786 GB`** (`785.5 MB`) | Bit-exact hotfile vs serial (`5.03 s` vs `183.40 s`) |
| `TNF-PORI-10` (`B=1`, `36×31`) | `126,380` | **`0.808 GB`** (`808.1 MB`) | Bit-exact hotfile vs serial (`5.33 s` vs `172.34 s`) |
| `1M-pt DCTA OTF` (`R1` worst-case, `36×32`) | `1,000,001` | **`6.527 GB`** (`6,526.9 MB`) | `<= 7.20 GB` R1 cap; `qtl2_diffs = 0` |
| `Operational 12× P4` (`24` resident slots) | `47,981 + 49,482` | **`6.923 GB`** (`6,923.0 MB`) | Fits 11 GB GTX 1080 Ti; `device_allocs` constant `13/13/13` |

---

## Reproducing the Charts

All 11 charts on this site (SVG + PNG each: 4 from `generate_charts.py`, 5 — the hero chart plus 4 community validation charts — from `render_v2_charts.py`, and 2 Exact 4-Wave WRT/XNL charts from `render_xnl_charts.py`) are deterministically generated from [`docs/site/data/benchmarks.json`](data/benchmarks.json), [`docs/site/data/community_validation.json`](data/community_validation.json), and [`docs/site/data/xnl_crown.json`](data/xnl_crown.json) using standard-library Python only:

```bash
python3 -I docs/site/scripts/generate_charts.py
python3 -I docs/site/scripts/render_v2_charts.py
python3 -I docs/site/scripts/render_xnl_charts.py
python3 -I docs/site/scripts/check_docs.py
```
