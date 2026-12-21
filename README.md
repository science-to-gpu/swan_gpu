# SWAN_GPU `v3.1.0` — Bit-Exact GPU Acceleration, Exact 4-Wave Physics, and Differentiable SWAN for SWAN 41.51

[![SWAN 41.51 Compatible](https://img.shields.io/badge/SWAN-41.51_Compatible-0284c7?style=flat-square)](https://swanmodel.sourceforge.io/)
[![CUDA validated: sm_61 | sm_120](https://img.shields.io/badge/CUDA_validated-sm__61_%7C_sm__120-059669?style=flat-square)](https://science-to-gpu.github.io/swan_gpu/benchmarks/)
[![Oracle Parity: 0 Bit Diffs](https://img.shields.io/badge/Oracle_Parity-0_Bit_Diffs-10b981?style=flat-square)](https://science-to-gpu.github.io/swan_gpu/benchmarks/#bit-exact-fidelity)
[![License: GPL-3.0-or-later](https://img.shields.io/badge/License-GPL--3.0--or--later-4f46e5?style=flat-square)](LICENSE)
[![Documentation](https://img.shields.io/badge/Docs-GitHub_Pages-0ea5e9?style=flat-square)](https://science-to-gpu.github.io/swan_gpu/)
[![AI Agents: llms.txt](https://img.shields.io/badge/AI_Agents-llms.txt-0f172a?style=flat-square)](https://science-to-gpu.github.io/swan_gpu/llms.txt)

> [!IMPORTANT]
> **Upstream Attribution & Non-Affiliation Notice**
> **SWAN (Simulating WAves Nearshore) 41.51** was created and is copyrighted by **Delft University of Technology (TU Delft)** (*Copyright © 1993–2024 Delft University of Technology*, licensed under **GNU GPL-3.0-or-later** — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)).
> **SWAN_GPU is an independent community GPU port** and is **not affiliated with, endorsed by, or maintained by TU Delft or the official SWAN development team.**

**SWAN_GPU** is a bit-exact, memory-lean, ahead-of-time compiled CUDA C++ port of official **SWAN 41.51** (`libswg`), hosted directly by SWAN's own Fortran front end. Every validated GPU path reproduces pristine serial SWAN 41.51 with **`0` bit differences** (`max |ΔHs| = 0.000000 m`), starts in under `0.5 s` with zero runtime compilation, and fails closed on unsupported options (running SWAN's embedded Fortran solver or aborting explicitly, never silently approximating). On real workloads, SWAN_GPU delivers **`13×–29×`** end-to-end speedups on single coastal basins (`sm_61` `[M]`), **`96.5×`** aggregate throughput on a GTX 1080 Ti (`B=396` `[M]`), and up to **`1,079.2×`** batched throughput on an RTX 5090 (`B=1024`, `[M]` vs loaded-host serial; **`~699×`** `[I]` cross-session vs quiet-host serial).

Beyond a direct GPU port, SWAN_GPU introduces **two algorithmic breakthroughs** for coastal wave physics and inverse modeling:

1. **Fast Exact 4-Wave Nonlinear Physics (`IQUAD=51–53`, WRT/XNL):** Replaces the 4-wave DIA approximation with SWAN's exact Webb–Resio–Tracy Boltzmann integral using a zero-global-scratch two-ring shared-memory GPU kernel (`893.0 KiB/pt → 0 B/pt` global scratch) and whole-grid pre-sweep hoisting — reaching **`7,823×`** per-point kernel speedup (`3.537 µs/pt`) and **`128.6×`** full-run hosted wall speedup on RTX 5090 (**`420.2×`** full-run hosted wall on GTX 1080 Ti `[M]`), with **`0` bit differences** against serial `IQUAD=51–53`.
2. **GPU-Native Differentiable SWAN (`libswg_adjoint.so` / `AdjointEngine`, upgraded in `v3.1.0`):** Computes exact reverse-mode adjoint sensitivities (`loss.backward()`-style gradients with respect to 2D bathymetry, bottom friction, uniform or spatial `VARWI` wind, water level, breaking parameters, and boundary spectra, including `LTA` & `DCTA` triads) through SWAN's stationary structured full-physics solver (`M1-POS`) while keeping every forward cubin 100% unchanged (`7+7+2` forward cubins bit-identical, `0` forward bit diffs). With `v3.1.0`'s selective stability-thresholded shift (`r = 0.50`, cutting compact Komen `TM01` bias `499×` to `+0.0043%` and Westh `10.4×` to `-0.1424%`), persistent `SwgAdjEngine`, and persistent ready-queue backward (`483` vs `24,252` launches), reverse-mode overhead on coastal reefs drops to **`2.12×–3.38×`** (`s2_cuda` `2.13×–3.38×`) on GTX 1080 Ti and **`3.20×–3.73×`** via C API / Python (`s2_cuda` **`3.18×–3.83×`**) on RTX 5090 `[M]`. In a **synthetic twin experiment** (noise-free SWAN observations, 16-parameter hidden reef on GTX 1080 Ti `sm_61` `[M]`), adjoint L-BFGS reduces seabed depth RMSE by **`92.2%–96.3%`** with **`0` cell crest error** (`6/6` starts across both reefs) versus **`0/3`** starts passing per deck for equal forward-evaluation finite differences (adjoint also ran `15–21` backward passes and took `2.26×–3.09×` longer wall time on `N_p=16`, whereas reverse-pass cost is independent of parameter count `[I]`, unlike finite differences).

## Fill the GPU: Peak Batch Parallelism vs Serial SWAN 41.51 `[M]`

![SWAN_GPU hero benchmark: VRAM-saturated batch parallelism vs serial SWAN 41.51](docs/site/assets/charts/hero_vram_batch_scaling.svg)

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
  filling the card with batched work** (see the [Scaling and Batch Planning Guide](#scaling-and-batch-planning-guide)).

---

## Performance at a Glance

### Single-Run Speedup (Real Coastal Basins & Canonical SWAN 41.51)

![SWAN_GPU Single-Run Speedup vs Pristine Serial SWAN 41.51](docs/site/assets/charts/speedup_single_run.svg)

| Case / Domain | Grid & Physics | Serial SWAN 41.51 `[M]` | GTX 1080 Ti `sm_61` `[M]` | RTX 5090 `sm_120` dev `[M]` | Parity vs Serial |
|---|---|---:|---:|---:|---|
| **TNF-MART-5** (JONSWAP)\* | `204×223` UTM, 9 iters, end-to-end | `64.40 s` | **`2.24 s` (`28.7×`)** | — | **Byte-identical `.mat`+`PRINT` (`0.0 m`)** |
| **TNF-MART-5** (Madsen `VARFR`)\*+ | `204×223` UTM, `IBOT=3`, end-to-end | `61.05 s` | **`2.20 s` (`27.7×`)** | — | **Byte-identical `.mat`+`PRINT` (`0.0 m`)** |
| **TNF-MART-5** (Collins `VARFR`)\*+ | `204×223` UTM, `IBOT=2`, end-to-end | `52.26 s` | **`1.94 s` (`27.0×`)** | — | **Byte-identical `.mat`+`PRINT` (`0.0 m`)** |
| **TNF-LASA-5** (Las Américas)\* | `221×377` UTM, 5 iters, end-to-end | `40.86 s` | **`2.23 s` (`18.3×`)** | — | **Byte-identical `.mat`+`PRINT` (`0.0 m`)** |
| **Tenerife Parent (`h01` verbatim)** | `291×195` sph CCM, 5 iters, end-to-end | `36.65 s` | **`2.15 s` (`17.1×`)** | — | **Byte-identical `.mat`+`.spec`+`PRINT` (`0.0 m`)** |
| **TNF-MEDA-10** (El Médano)\* | `351×350` UTM, 3 iters, end-to-end | `31.72 s` | **`2.44 s` (`13.0×`)** | — | **Byte-identical `.mat`+`PRINT` (`0.0 m`)** |
| **Canairy Parent** (`B=1` solve) | `291×195` sph (`48k` pts), `NoDia` | `28.65 s` | **`0.62 s` (`46.5×`)** | **`0.26 s` (`111.1×`)** | **0 bit diffs (`b5c34653`)** |
| **Canairy Nest** (`B=1` solve) | `315×246` sph (`49k` pts), `NoDia` | `30.93 s` | **`0.70 s` (`43.9×`)** | **`0.29 s` (`107.7×`)** | **0 bit diffs (`5c8229b7`)** |
| **Haringvliet01** (`B=1` solve) | `99×89` Cart (`5.2k` pts), full DIA | `20.79 s` | **`0.91 s` (`22.7×`)** | **`0.41 s` (`51.1×`)** | **0 bit diffs (`d1817753`)** |

<sub>\* 6 real Tenerife runs across 4 basins (`h01` parent + `TNF-MART-5` ×3 friction variants + `TNF-LASA-5` + `TNF-MEDA-10`). The 5 child-run timings were measured at commit `40fe94f` on diagnostic copies with `DISSURF` omitted from `BLOCK` (that output combination was not yet admitted then; `h01` parent ran verbatim with zero edits, verifying `parent.mat`, `takeoffs.spec`, and `PRINT`; child runs verified `.mat` and `PRINT`). In `v2.0.0` the verbatim release decks including `DISSURF` run on the strict `sm_61` release build with `0 / 3,138,359` float diffs vs serial SWAN 41.51; their end-to-end timings were not re-measured `[U]`. + Madsen (`IBOT=3`) and Collins (`IBOT=2`) spatially variable friction (`VARFR=1`) ran at `40fe94f` on the validation build (`SWG_ADMIT=implemented`, `0` bit diffs); all three rows have since been promoted and are `gpu-validated` (`strict`, `sm_61` and `sm_120`) among the `34` explicit `features.yaml` rows of `v2.0.0`. RTX 5090 (`sm_120`) single-run (`B=1`) timings in this table come from development run `82e536b` (strict FP, `0` bit diffs), taken before the `v2.0.0` `sm_120` release promotion and not re-measured on the release build `[U]` (the `sm_120` hero batch-scaling curve above is a native release-slot measurement at `26d7b52` `[M]`, receipt `c1d7728265d7…`).</sub>

### Operational 12× Nesting, GPU Generation Scaling & Batched Inverse Bathymetry

![SWAN_GPU Generation Scaling: GTX 1080 Ti vs RTX 5090](docs/site/assets/charts/gpu_generation_scaling.svg)

- **Operational `12× parent → nest` (`swg-serve`, 24 MAT-5 files, `0 / 12.89M` diffs):** **`11.05 s`** (`64.7×` `[I]` vs `12×` single-pair serial equiv `714.9 s`; `13.2×` vs 16-rank MPI) on a release-validated **GTX 1080 Ti (`sm_61`)**, dropping to **`3.54 s`** (**`202×` `[I]`**, `3.12×` cross-host vs `sm_61`, `41.1×` vs 16-rank MPI) on an **RTX 5090 (`sm_120`, 33.7 GB, development validation build `82e536b`)** (`6.92 GB` VRAM; `0` loop allocations).
- **Batched Inverse Bathymetry (`FullPhysEngine`, zero disk I/O):** **`18.01 s`** (`sm_61`) / **`5.79 s`** (`sm_120`, development validation build) for 64 seabed variants of `FIX-WD-5` (**`42.62 s`** for `TNF-MART-5 B=100` on `sm_120`, `156×` `[I]` vs serial equiv); kernel-only batched throughput reaches **`28.2 ms/case` (`1,016×` `[I]`, `64×` repeated forcing)** on Canairy Parent `B=64` on RTX 5090.

## Scaling and Batch Planning Guide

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

## Is It Identical to Official SWAN 41.51?

**Yes — bit-for-bit on every strict-FP validated path.** Every GPU routine reproduces the exact serial Gauss–Seidel read versions, operation order, and math of pristine serial SWAN 41.51 (`gfortran -O`, SHA-256 pinned tarball in [`oracle/SHA256SUMS`](oracle/SHA256SUMS)). Across our live **[14-deck Community Validation Suite](https://science-to-gpu.github.io/swan_gpu/validation/)**, shipped release `swangpu` (`SWG_FALLBACK=none`, `15` authoritative CUDA dispatches) matched serial SWAN 41.51 across **`52 / 52` byte-identical output files**, **`144,417,640` float32 words** (`142,460,890` AC2 + `1,956,750` MAT), and **`1,366` table values** with **`0` bit differences**:

![Real 2D Coastal Wavefields: Serial SWAN 41.51 vs Release CUDA SWAN_GPU](docs/site/assets/charts/community_2d_wavefields.svg)

![SWAN_GPU Community Validation Scorecard](docs/site/assets/charts/community_testbank_parity.svg)

- **Fail-Closed by Construction:** Before launching any GPU kernel, `libswg` evaluates every reachable option against [`features.yaml`](features.yaml) and the active slice predicate. Unsupported options never silently approximate: by default (`SWG_FALLBACK=cpu`), the run executes SWAN 41.51's embedded Fortran solver seamlessly (`advance_status = 1`) and records why in `PRINT` and `swg_run.jsonl`; with `SWG_FALLBACK=none`, GPU dispatch aborts explicitly with **`advance_status = -4`** (recording a terminating error in `PRINT`/`Errfile` without writing `norm_end` or scored outputs).
- **Ahead-of-Time Native SASS Only:** Zero Python, zero JAX, zero runtime PTX JIT (`0` embedded PTX files verified by `cuobjdump -lptx`), `0 B` register spills on both `sm_61` and `sm_120`, and `<= 0.5 s` cold start.

---

## Exact Nonlinear 4-Wave Physics (S_nl4 / WRT / XNL) on GPU

In standard wave modeling, the Discrete Interaction Approximation (DIA, `IQUAD=2`) replaces the full Boltzmann integral of resonant four-wave interactions ($S_{\mathrm{nl4}}$) because the exact Webb–Resio–Tracy (WRT / XNL, `IQUAD=51/52/53`) formulation is orders of magnitude slower on CPUs (`27.7–54.0 ms` per grid point per iteration in serial Fortran). **`v2.2.0` promotes SWAN 41.51's exact WRT / XNL quadruplet physics (`IQUAD=51` deep, `IQUAD=52` depth-scaled `DSCALE`, `IQUAD=53` finite-depth exact) to `gpu-validated` (`strict` FP, `sm_61` + `sm_120`) with `0` IEEE-754 bit differences against pristine serial SWAN 41.51 on both GTX 1080 Ti (`sm_61`) and RTX 5090 (`sm_120`).**

![SWAN_GPU Exact Nonlinear 4-Wave Physics Benchmark](docs/site/assets/charts/xnl_4wave_speedup.svg)

### How SWAN_GPU Achieves `1,483×`–`7,823×` Per-Point vs Serial SWAN & `39×`–`50×` Per `pure_iter` vs Legacy GPU (`0 B/pt` Scratch)

1. **Pre-Sweep Whole-Grid Hoisting (`<= 4` passes/iteration):** SWAN evaluates $S_{\mathrm{nl4}}$ once per grid point per iteration, but naive per-wavefront evaluation fragments GPU parallelism across small Gauss–Seidel diagonals. SWAN_GPU hoists all eligible wet points (`URSELL < PTRIAD(3)`, pre-rescaled `EMAX`, exact boundary-strip preservation) into at most `4` dense whole-grid passes per iteration while preserving serial Gauss–Seidel read versions (`0 / 522,900` shadow-proof diffs, `0 / 189,216` 3-seed permutation diffs `[M]`).
2. **2-Ring Shared-Memory Zero-Global-Scratch Kernel (`893.0 KiB/pt → 0 B/pt`):** Legacy GPU WRT ports spill `914,472 B/point` (`893.0 KiB/pt`, i.e., `8.52 GiB` / `9.14 GB` on a `100×100` grid) of intermediate pair buffers to global VRAM. SWAN_GPU's 2-Ring SMEM kernel (`k_xnl_2ring_smem`, `blk=128` on `sm_61` / `blk=160` on `sm_120`) streams resonance-locus contributions inside **`13.5 KiB` shared memory (`13,792 B`)** with **`0 B/pt` global pair scratch**, **`64` registers**, **`0` spills / `0 B` local memory** across all 4 DSOs on both `sm_61` and `sm_120`, **`7` / `6` active CTAs/SM**, `1.03 MiB` shared active plan slab, and native `sm_120` opt-in SMEM verified up to **`88,016 B` (`86 KiB`, `msc=56, mdc=108`)** (`0` bit diffs, single & multi-thread `[M]`).
3. **Verbatim `XnlRec48` Active-Only Locus Tables & Exact Fortran Drain Order:** Precomputes the compact active-only resonance locus tables on host/device using SWAN's exact `XNL` discretization and drains diagonal/off-diagonal contributions in exact Fortran summation order (`--fmad=false`), reproducing `XNL_MAIN` bit-for-bit across `IQUAD=51`, `52`, and `53` (**`0 / 11,880`** direct verbatim Fortran `XNL_MAIN` `.o` oracle words plus **`0 / 66,240`** CUDA-vs-CPU-2Ring regression words = `78,120` standalone words on both `sm_61` and `sm_120` `[M]`).
4. **Fused `M1-POS` Integration (`kSmemMemnl4`) with Zero Cost on Non-XNL Decks:** Integrates hoisted `MEMNL4` directly into the `M1PosFast` sweep engine (`0` solve-loop allocations, `16/16` batched `G=B` active slots bit-exact vs serial `bbd80445`) while preserving **`0` bit differences** across `72/72` Haringvliet DIA sweeps with **`+0.07%`** (`sm_61`) and **`+0.40%`** (`sm_120`) paired median delta vs external pre-XNL baseline `[M]`.

| Metric (`MSC=31 × MDC=36`, `IQUAD=51`, Paired ABBA) | Own-Host Serial SWAN 41.51 `[M]` | GTX 1080 Ti `sm_61` `[M]` | RTX 5090 `sm_120` `[M]` | Parity / Verification (by Comparator) |
|---|---:|---:|---:|---|
| **Standalone `XNL` (`N=10,000` pts)** | `53.99 ms` (`sm_61` host) / `27.67 ms` median (`26.63–34.20 ms` range, `sm_120` host) | **`36.41 µs/pt` (`1,483×` per-point vs serial · `21.1×` vs legacy CUDA; `d9b3139`: `36.21 µs/pt`)** | **`3.537 µs/pt` (`7,823×` per-point vs median serial · `7,530×` vs fastest trial · `33.1×` vs legacy CUDA · `282.7k pts/s`)** | **`0 / 11,880` Fortran `.o` oracle** + **`0 / 66,240` CUDA-vs-CPU** (`sm_61` & `sm_120`) |
| **Standalone `XNL` Steady-State (`N=100,000` pts)** | `27.67 ms/pt` median (`26.63–34.20 ms/pt`, `sm_120` host) | — | **`4.832 µs/pt` (10-trial median, range `3.617–5.204 µs/pt`, E2 `3.586 µs/pt` · `5,726×` per-point vs serial · `34.0×` vs legacy CUDA · `206.9k pts/s`)** | **`0` diffs vs legacy CUDA** (E2 `IQ51/52/53`: `3.586 / 3.618 / 4.367 µs/pt`) |
| **Real 2D `100×100` E2E Iteration (`pure_iter` vs legacy GPU)** | — | **`0.396 s/iter` (`39.64 µs/pt` · `38.96×` per `pure_iter` vs legacy S2; `d9b3139`: `39.41×`)** | **`65.86 ms/iter` (`6.59 µs/pt` · `49.75×` per `pure_iter` vs legacy S2 `3.28 s`)** | **`0 / 11,161,116` CUDA-arm bins** (`hoist-m1pos`/`hoist-s2` vs `legacy-s2`, `0` allocs, both cards) |
| **Global Pair Scratch / Shared Memory** | — | **`0 B/pt` global** (`13.5 KiB` SMEM, `7` CTAs/SM) | **`0 B/pt` global** (`13.5 KiB` SMEM, `6` CTAs/SM, `86 KiB` opt-in OK) | **`100%` scratch eliminated** (`914,472 B/pt` = `893.0 KiB/pt → 0 B/pt`; `8.52 GiB` / 10k pts) |
| **Registers / Spills / PTX (`4/4` DSOs)** | — | **`64` regs · `0` spills · `0` PTX** `[M]` | **`64` regs · `0` spills · `0` PTX** (`4/4` DSOs `[M]`) | **`0/0/0`** `compute-sanitizer` (`sm_61` & `sm_120` `[M]`) |
| **Conservation, Release Gate & Mutants (`IQ51/52/53`)** | Reference `Q_CHKCONS` | **`\|I_GPU − I_Fortran\| = 0.0`** · pre-tail `r_N = 5.61×10⁻⁸` | **`3/3` release-strict `M1-POS` exact + `4/4` refusals** (`56/56` cross-host) | **`21/21` mutants killed** · `14/14` crown decks (`56/56` files) |

![SWAN_GPU Exact 4-Wave Validation & Conservation Scorecard](docs/site/assets/charts/xnl_4wave_validation.svg)

<sub>Release admission scope (`v2.2.0`–`v2.4.0`): release `swangpu` admits Cartesian stationary `PRECOR` full-circle `LADDS=0` `GEN3 WESTH` (`SWIND5`, `IWCAP=7`, `ISURF=0/1`, `IBOT=0..3`, `ITRIAD=0/1/5`) decks with `IQUAD=51/52/53` in strict Mode 1 (`XNL.IQ_SEARCH=0`, `XNL.CFG_EXISTS=0`). Unpromoted `IQUAD=51–53` combinations (`ICUR=1`, `ICOND=4`, `NSTATC=1`, `DYNDEP=1`, `PROPSC=3`, `GEN3 KOMEN`, `1D`, `LADDS=1`, `LPREDT` cold-start without `PRECOR`, spherical `KSPHER=1`), external `xnl4v5.cfg`, experimental `SWG_XNL_MODE=fast` / `SWG_XNL_LAG`, and `prod` DSOs remain 100% fail-closed refused (embedded Fortran fallback with `SWG_FALLBACK=cpu` or status `-4` with `SWG_FALLBACK=none`). Full-run hosted `IQUAD=51` (`21×21 × 31×36`, forced `N=6`, `0` bit diffs `[M]`): `168.9 s` serial vs `0.40 s` GPU (**`420×`** end-to-end wall / **`891×`** per-iter) on `sm_61` and `52.32 s` serial vs `0.407 s` GPU (**`128.64×`** end-to-end wall / **`656.3×`** per-iter) on `sm_120`. Own-host serial `gfortran -O` standalone references (`12` trials `[M]`): `sm_61` host `53.99 / 53.15 / 55.18 ms/pt` (`IQUAD=51/52/53`; `d9b3139` `sm_61` paired receipt: `36.21 µs/pt` standalone, `39.41×` 2D `pure_iter`), `sm_120` host `27.67` median (`26.63–34.20` range; `7,530×` vs fastest trial) / `26.26` / `29.79 ms/pt` (attested oracle `013bcd2ff679…`, `56/56` cross-host byte-identical to `bbd804459840…`).</sub>

---

## GPU-Native Differentiable SWAN (`libswg_adjoint.so` / `AdjointEngine`, `v3.1.0`)

**SWAN_GPU `v3.1.0`** upgrades the independent C99/CUDA reverse-mode adjoint library built by default in Release FP32 as a separate library (**`libswg_adjoint.so`**, `SONAME=libswg_adjoint.so.1`, exact `13` `swg_adj_*` C ABI exports, `0` RPATH/RUNPATH, `0` PTX, `0` register spills) and Python zero-copy NumPy/DLPack wrapper (**`swg_batch.AdjointEngine`**) that computes exact sensitivities through stationary `M1-POS` SWAN solves with **`0` forward solver edits** (`7+7+2` forward cubins in `libswgcore.a`, `libswg_host.so`, and `libswg_batch.so` remain 100% bit-identical on both `sm_61` and `sm_120`, with `0 / 5,301,504` spectral-bin replay diffs vs pinned serial SWAN 41.51 `bbd80445` on `sm_61` and cross-host attested `013bcd2f` on `sm_120`, `53/53` outputs byte-identical to `bbd80445` `[M]`):

- **Differentiable parameters & observables (`VARWI` & `LTA` verified on both `sm_61` and `sm_120` `[M]`):** Gradients w.r.t. 2D bathymetry (`depth`), water level (`wlev`), uniform or spatial bottom friction (`cf`, `VARFR` `IBOT=1/2/3`), uniform or **spatial `VARWI` wind** (`[B, 2]` or `[B, 2, N]`, `SWIND3`/`SWIND5`), surf-breaking parameters (`psurf`), boundary spectra (`bc_spec`), and hotfile initial spectra (`initial_ac2`, `ICOND=4`) across `DCTA` (`ITRIAD=5`) and **`LTA` (`ITRIAD=1`, incl. `B>1, G=1`)** from 9 differentiable ROI observables (`HS`, `HS2`, `TM01`, `DIR`, `DSPR`, `QB`, `DISSURF`, `UBOT`, `URMS`) plus full `AC2` spectra (argmax `RTP`/`PDIR`/`TPS` fail closed with `SWG_ADJ_E_NONDIFF`). On both `sm_61` and `sm_120`, `9/9` `VARWI`/`LTA` (`B=1/4, G=1/4`) cases + `ITRIAD=0` negative control pass with `0 / 48,384` case-0 oracle & `0` batch diffs, `max VJP L2 = 1.811e-7`, and real FD agreement (`lta 0.00115%`, `varwi_komen 0.044%`, `varwi_westh 0.134%`).
- **Explicit dual-mode contract & `v3.1.0` selective stability-thresholded shift (`r = 0.50`, no silent fallback):**
  - `mode="discrete"` (Mode B): exact finite-$K$ reverse-mode AD through SWAN's executed Gauss–Seidel sweeps and executed Thomas solve (binomial/Revolve checkpointing or host spill); fail-closed refuses `IQUAD=2` with wind (`SWG_ADJ_E_UNSTABLE`).
  - `mode="dia_implicit"` (Mode P): explicit caller opt-in diagonally preconditioned defect-correction transpose for wind-sea `IQUAD=2` DIA decks using the `v3.1.0` selective shift $D(r) = \max(0, (\Delta_{\text{raw}} - r|M_{ii}|)/(1+r))$ (`r = 0.50`, positive-diagonal guard `M > 0`; `0` extra VRAM, `0` forward edits, bit-identical to `discrete` when `IQUAD=0`). In CPU FP64 tests on both hosts (`s1_thresh_shift` `[M]`), this cuts compact `komen25 K=10` `TM01` bias **`499×`** (`-2.165% -> +0.0043%` Gaussian; `229×`, `-1.994% -> +0.0087%` uniform) and `westh25 K=15` **`10.4×`** (`-1.488% -> -0.1424%` Gaussian; `5.4×`, `-1.431% -> -0.2673%` uniform) while staying stable on `westh25 K=25` (`G4 = 1.002`), passing compact `G2 <= 1.96e-15` (`sm_61` dev host) / `<= 2.17e-15` (`sm_120` host), and bypassing `95.1%–99.3%` of shifted-Thomas solves (`~80%` on `haringvliet01`), with `4/4` GPU matched-$K$ oracle parity (`0 / 48,384` diffs, `L2 <= 1.22e-7`) on both `sm_61` and `sm_120` `[M]`.
- **Persistent `SwgAdjEngine` + persistent ready-queue backward (`483` vs `24,252` launches; `13.98` vs `27.58 GB` D2D on `haringvliet01 B=8`; paired AB/BA idle GPU, Revolve `c=8`, `0` spills, `0` loop allocations `[M]`):**

| Deck (`G=1`, `c=8` Revolve) | Mode & `K` | Batch `B` | GTX 1080 Ti `sm_61` C / Py `[M]` | RTX 5090 `sm_120` C / Py `[M]` | Status & Notes |
|---|---|---:|---:|---:|---|
| **`m1b_surf`** (coastal breaking reef) | `discrete`, `K=15` | `1` / `8` | **`3.18×` / `2.12×`** (`taped 1.001×`) | **`3.20×` / `3.28×`** (`taped 0.995–1.000×`) | Verified `sm_61` & `sm_120` (`s2_cuda`: `3.20/2.13×` `sm_61`, `3.18/3.42×` `sm_120`) |
| **`m1b_roi_surfspot_a`** (wind + DIA + triads reef) | `dia_implicit`, `K=15` | `1` / `8` | **`3.38×` / `2.31×`** (`taped 1.000–1.001×`) | **`3.54×` / `3.73×`** (`Py 3.54/3.72×`, `taped 0.998–1.002×`) | Verified `sm_61` & `sm_120` (`s2_cuda`: `3.38/2.32×` `sm_61`, `3.55/3.83×` `sm_120`) |
| **`haringvliet01`** *(experimental)* | `dia_implicit`, `K=18` | `1` / `8` | **`6.07×` / `6.27×`** (`s2_cuda 6.10/6.37×`) | **`6.29×` / `5.93×`** (`Py 6.28/5.92×`, `s2_cuda 6.35/6.76×`)\* | **Experimental** (`<= 6.76×` all 6 rows `< 8.0×` ADR-0009 bar; `PHILIM` non-smoothness) |

<sub>\* Honest `G6` harness & denominator disclosure (`v3.1.0`): on **`sm_61`**, **`6/6` rows PASS (`g6_capi_sm61.json` `passed: true`)** with all C/Py untaped forwards within `0.999×–1.015×` of `s2_cuda`. On **`sm_120`**, all `6/6` rows are now `<= 6.76×` (well below `ADR-0009`'s `8.0×` bar): `haringvliet01 B=8` reverse wall drops `4,024.5 -> 3,214.6 ms` (`-20.1%`, `8.32× -> 6.76×` `s2_cuda`, `5.93×` C / `5.92×` Py) and C untaped forward drops `868.2 -> 542.9 ms` (`-37.5%`, narrowing the C-vs-`s2` gap from `+384.8 ms` to `+66.7 ms` vs `476.2 ms` `s2_cuda` — eliminating `82.7%` of the gap). Under `v3.1.0`'s tightened `6.5× / 1.05×` harness gate, `5/6` rows pass on `sm_120` while experimental `haringvliet01 B=8` reads `6.76×` `s2_cuda` & `1.140×` C untaped (`1.142×` Py), setting top-level `g6_capi_sm120.json` `passed: false`. `haringvliet01` stays classified as **experimental** (`PHILIM` kink-band non-smoothness is an irreducible limit of unmodified SWAN 41.51 under zero forward edits).</sub>

- **Blind 2D reef bathymetry inversion — synthetic twin experiment (`G5-lite`, GTX 1080 Ti `sm_61` `[M]`, re-verified with `v3.1.0` `r = 0.50`; `sm_120` `[U]`; noise-free SWAN observations, 16-parameter reef, `3` starts × `2` reefs):** Adjoint L-BFGS passes **`6/6` starts** (`3/3` on `m1b_surf` `discrete`, `3/3` on `m1b_roi_surfspot_a` `dia_implicit`), cutting depth RMSE by **`92.2%–96.3%`** (`92.18%–96.28%`), held-out $H_s$ RMSE by **`88.6%–96.5%`** (`88.63%–96.47%`), with **`0.0` cell crest error** and **`0` bit diffs** on cold-verified finalists vs pristine serial SWAN 41.51 — compared to **`0/3` starts passing per deck** for **equal forward-evaluation** finite differences (`0.5%–29.0%` depth drop, `2.2–14.3` cell crest error). Note that matching forward evaluations does not match wall time on 16 parameters: adjoint also ran `15–21` backward passes and took `2.26×–3.09×` longer wall time on `N_p=16`, whereas reverse-pass cost is independent of parameter count `[I]`, unlike finite differences.
- **Fidelity, verification & honest scope disclosures (`[M]`):**
  - **Dual-card GPU proofs (`sm_61` & `sm_120`) + CPU proofs:** `44/44` derivative blocks (`352` pairs) pass **CPU FP64 (dev host)** dot-product & Taylor-decay anchor checks (`<= 10⁻¹⁰` visit / `<= 10⁻⁸` sweep); on **both `sm_61` and `sm_120`**, `20` repeated/permuted GPU backwards (`discrete` & `dia_implicit`) give `0` bit diffs (`cos=1.0`, `L2=0.0`), `6/6` `compute-sanitizer` runs (`memcheck`/`racecheck`/`initcheck`, resident + host-spill) = `0` errors/warnings/hazards, `6/6` persistent-engine reuse/mutation contracts PASS, and rotated/nautical/energy conventions (`ALPC`/`BNAUT`/`DNORTH`/`INRHOG`/`RHO`) give `0 / 48,384` forward & `0 / 5,376` BC diffs; the CPU `pybridge` contract suite passes `130/130` + `130/130` UBSan + `12/12` compiled mutants killed on **both hosts**.
  - **Real FP32 finite-difference matrix (`B4`, BOTH `sm_61` AND `sm_120` `[M]`):** Under the amended `32-ULP` well-conditioned selector, **`43 PASS / 63 UNSCORED / 0 FAIL`** on both cards (max relative error **`1.613%`** on `warm` `initial_ac2 → QB`; `fetch K=2 HS` wind has `2 PASS` at `0.160%`/`0.607%` + `1 UNSCORED`, while non-fetch multi-iteration `wind` `K>1` stays unscored under FP32 FD). *(Historical note: under the pre-polish step selector, `47/48` passed of `103` candidate pairs with one `7.70%` FP32 step-cancellation outlier on `warm` `initial_ac2 → DISSURF` vs `5%`, while FP64 tangent/anchored checks agreed to `10⁻⁸`.)*
  - **Fail-closed refusals & unverified adapters:** `mode="ift"` (Mode A), Exact 4-Wave `IQUAD=51–53`, `prod` FP builds, non-stationary/unstructured/curvilinear/S2 decks, and argmax observables (`RTP`/`PDIR`/`TPS`) are **100% fail-closed refused** in v1. Lazy DLPack adapters `swg_batch.torch_op` and `swg_batch.jax_op` carry **`FRAMEWORK_VERIFIED = False`** (contract & stub-tested only; live PyTorch/JAX runtime execution is `[U]`).

See the full **[Differentiable SWAN Guide](https://science-to-gpu.github.io/swan_gpu/differentiable-swan/)** for build flags, C ABI (`src/adjoint/abi/adj_capi.h`), Python `AdjointEngine` examples, and verification receipts.

---

## Installation & Build (60-Second Quickstart)

### Prerequisites
- Linux x86_64 with `gfortran`, `g++` (C++17), `cmake >= 3.24`, `ninja`, `perl`, `python3` (stdlib only for verification)
- NVIDIA CUDA Toolkit (`nvcc`, `cudart`) + compatible NVIDIA GPU (or use `--preset cpu` for CPU-only validation/debugging)

### 1. Clone and Fetch Official SWAN 41.51 (SHA-256 Verified)

SWAN 41.51's upstream tarball is **not vendored** in git; `scripts/fetch_swan.sh` downloads it directly from TU Delft / SourceForge and verifies every SHA-256 checksum in [`oracle/SHA256SUMS`](oracle/SHA256SUMS):

```bash
git clone https://github.com/science-to-gpu/swan_gpu.git
cd swan_gpu
scripts/fetch_swan.sh
```

### 2. Build the Pristine Serial Reference Oracle (Optional, for Verification)

```bash
scripts/build_oracle.sh serial
# Builds oracle/build/serial/swan.exe (gfortran -O, ~15 s)
```

### 3. Build `libswg` and Hosted `swangpu`

Set `SWG_CUDA_ARCH` to your GPU compute capability (e.g., `61` for GTX 1080 Ti, `86` for RTX 3090, `89` for RTX 4090, `120` for RTX 5090):

```bash
export SWG_CUDA_ARCH=61              # match your GPU compute capability
scripts/build.sh cuda                # builds libswg_host.so, libswg_adjoint.so, swg-serve, swg-replay, tests, host/swangpu
```

Or build a self-contained relocatable runtime bundle (`bin/swangpu`, `bin/swg-replay`, `lib/libswg_host.so`):

```bash
scripts/install_runtime.sh build/cuda ./dist/swan_gpu
```

For CPU-only development or ASan/UBSan testing (no GPU required):

```bash
scripts/build.sh cpu --test
```

For reproducible container builds (recipe verified `[M]` by a rootless Podman build (`sm_61`) + CPU-only container smoke; Docker engine and in-container GPU runs are not yet verified `[U]`):

```bash
podman build -f docker/Dockerfile --build-arg SWG_CUDA_ARCH=61 -t swan_gpu:sm61 .
# (Docker takes the same arguments; pass SWG_CUDA_ARCH=<arch> for your GPU)
```

See [`docker/README.md`](docker/README.md) and [Getting Started](https://science-to-gpu.github.io/swan_gpu/getting-started/) for all architectures (`61`, `80`, `86`, `89`, `90`, `120`) and why untested prebuilt fatbins are not published.

---

## Example Run & Bit-Identity Verification

`swangpu` is a **drop-in replacement** for `swan.exe` — run it directly inside any standard SWAN 41.51 case directory containing an `INPUT` file:

```bash
# 1. Stage the official SWAN 41.51 Haringvliet test case into two fresh directories
mkdir -p /tmp/swan_demo/{serial,gpu}
cp external/testcases/haringvliet/* /tmp/swan_demo/serial/
cp external/testcases/haringvliet/* /tmp/swan_demo/gpu/

# 2. Run pristine serial SWAN 41.51
(cd /tmp/swan_demo/serial && /path/to/swan_gpu/oracle/build/serial/swan.exe)

# 3. Run SWAN_GPU (strict fail-closed GPU dispatch)
(cd /tmp/swan_demo/gpu && SWG_FALLBACK=none /path/to/swan_gpu/build/cuda/host/swangpu)

# 4. Inspect the machine-readable dispatch record
cat /tmp/swan_demo/gpu/swg_run.jsonl
grep "SWG:" /tmp/swan_demo/gpu/PRINT

# 5. Verify bit-exact parity across every output file (.mat, .tab, .spc, .hot)
PYTHONPATH=tools python3 -m swgcmp compare \
  /tmp/swan_demo/serial /tmp/swan_demo/gpu \
  --mode strict --out /tmp/swan_demo/cmp.json
```

Expected dispatch line in `PRINT`:
```text
 SWG: solve backend=cuda reason=all 12 reachable feature rows are gpu-validated
```

---

## Current Validation & Release Status (`v3.1.0`)

| Area | Status | Details |
|---|---|---|
| **Option accounting (`v3.1.0`)** | **`128 / 128`, `0` gaps** | `59` gpu-validated + `62` gpu-implemented + `7` host-io (see below); machine census `docs/FULL_RELEASE_MATRIX.json`. |
| **Differentiable SWAN (`v3.1.0`)** | **`libswg_adjoint.so` (`sm_61` + `sm_120` `[M]`)** | Built by default in Release FP32 as a separate library (`SWG_BUILD_ADJOINT=ON`, lazy `swg_batch.AdjointEngine`): `7+7+2` forward cubins bit-identical on `sm_61` & `sm_120` (`0 / 5,301,504` replay diffs vs pinned `bbd80445` / attested `013bcd2f`), `13` C ABI exports, `SONAME=libswg_adjoint.so.1`, `0` RPATH/PTX/spills, `6/6` sanitizers `0` & `6/6` reuse contracts PASS on both cards, `130+130 UBSan+12` CPU `pybridge` PASS on both hosts; `44/44` anchors (`352` pairs, CPU FP64 dev host); `v3.1.0` selective shift `r=0.50` (`komen25 K=10` bias `499×` to `+0.0043%`, `westh25 K=15` `10.4×` to `-0.1424%`, `G2 <= 1.96e-15`/`2.17e-15` CPU FP64 both hosts; `4/4` GPU matched-$K$ `0/48,384` diffs, `L2 <= 1.22e-7` both cards); persistent `SwgAdjEngine` + ready-queue backward (`483` vs `24,252` launches): reefs `2.12×–3.38×` (`s2` `2.13×–3.38×`) on `sm_61` & `3.20×–3.73×` C/Py (`s2` `3.18×–3.83×`) on `sm_120`, `6/6` `sm_61` G6 PASS (`haringvliet01 B=8` `6.37×`/`6.27×`), `sm_120` all `6/6 <= 6.76×` (`5/6` under `6.5×/1.05×` bar; experimental `haringvliet01 B=8` `s2=6.76×` / C untaped `542.9` vs `476.2 ms` = `1.140×`, `g6_capi_sm120.json` `passed: false`); **`VARWI=1` GPU & `ITRIAD=1` `LTA` (`9/9` + neg control, `L2 <= 1.811e-7`) AND `B4` (`43 PASS / 63 UNSCORED / 0 FAIL`, max `1.613%`) promoted to `[M]` on BOTH `sm_61` & `sm_120`**; synthetic twin 2D reef inversion (`G5-lite`, `sm_61` `[M]`, `sm_120` `[U]`, noise-free SWAN obs, 16-param reef): `92.2%–96.3%` depth RMSE drop / `0` crest error (`6/6` vs `0/3` equal forward-eval FD; adjoint took `2.26×–3.09×` longer wall time on `N_p=16`); `haringvliet01` experimental (`PHILIM` non-smoothness); `ift`/`IQUAD=51–53`/`prod` refused; `torch_op`/`jax_op` `FRAMEWORK_VERIFIED=False`. |
| **Release architectures** | **`sm_61` + `sm_120` 100% natively measured `[M]`** | `SWG_VALIDATED_CUDA_ARCHS` (`61;120`): **all `59/59` `gpu-validated` values (`46/46` explicit `features.yaml` rows) are natively measured `[M]` on BOTH `sm_61` (GTX 1080 Ti) AND `sm_120` (RTX 5090, CUDA 13.1, commit `ea4f9f6`, receipts `b23a5191d0cf…` & `5bc43ef548d7…`)** — `29/29` post-flip release promotion decks (`118/118` cross-host output files 100% byte-exact vs attested `013bcd2f…` and pinned `bbd80445…`), direct release `swg-serve` (`crc32=b41bc252`) & `batch_fp_tool` (`sha256=df85dded…`), `15/15` `compute-sanitizer` (`0/0/0`), `4/4` CUDA 13.1 DSOs `0` spills / `0` lmem / `0` PTX / `0` release mutants — closing the historical `v2.3.0` `sm_120` `[I]/[U]` caveat. See [Release Policy §3](https://science-to-gpu.github.io/swan_gpu/release-policy/). |
| **Honest `[M]` per-slice speed profile** | **`sm_61` & `sm_120` `[M]`** | `M1-POS GEN3 KOMEN` (`haringvliet01`, `0` diffs): **`15.69×`** wall (`21.2×` solve, `0.996×` vs `WESTH`) on `sm_61`, **`17.24×`** wall (`36.30×` solve) on `sm_120`; `OPTG=5` unstructured (`f32harin`, `5,798` active verts, `mean_level_width=15.64`, `0` diffs): **`0.93×`** on `sm_61` (slower at `B=1` on small mesh), **`2.35×`** wall (`2.47×` solve) on `sm_120`; `S2` obstacles/diffraction (`0` diffs): **`0.34–1.02×`** wall (`0.86–1.07×`/iter) on `sm_61`, **`1.05–1.06×`** wall (`1.26–1.32×`/iter) on `100×100` `N=6` (`0.50–0.53×` pinned) on `sm_120`; hosted `IQUAD=51` (`21×21`, `N=6`, `0` diffs): **`420×`** wall (`891×`/iter) on `sm_61`, **`128.64×`** wall (`656.3×`/iter) on `sm_120`; `P3` (`10^6`-pt): serial `652 s` (`4.83 GB` / `4.50 GiB` RSS) `[M]`, hosted GPU `[U]` (host RSS `~16.8 GB` / `15.67 GiB` `[I]` > `12 GiB` dev-host lane cap, + `4 GiB` free-RAM margin). |
| **Stable `v2.x` / `v3.x` contracts, `swg-serve` v4, `tools/swg-batch` & `docker/`** | **Contract-tested & container recipe** | Additive-only `v2.x` / `v3.x` stability contracts (introduced in `v2.x`, continuing unchanged across `v3.x`) for `swg_run.jsonl` and `swg-serve/1` NDJSON (plus Dockerfile static lint) pinned by `tests/contracts/test_v2_contracts.py` (`1059/1059` probes + live CPU/CUDA); `swg-serve` v4 (`load_stage21`/`run_stage21` `G=B` + `dsxs_fast` `DISSURF` + GPU `SPECOUT`); recommended `tools/swg-batch` CLI (`55/55` unit tests in `tools/swg_batch/test_swg_batch.py`); `docker/Dockerfile` (`SWG_CUDA_ARCH=<arch>`, recipe verified `[M]` by rootless Podman `sm_61` build + CPU-only smoke; Docker engine & in-container GPU `[U]`). |
| **`prod` FP profile** | **Parked** | The FMA-contracted `prod` profile measured only `1.09–1.14×` over `strict` on RTX 5090, below the `1.15×` bar: every public number is `strict` FP. |
| **Validated GPU paths** | **`strict`: `sm_61` `[M]` + `sm_120` `[M]` (all `59/59`)** | Regular Cartesian & spherical grids + **unstructured triangular meshes (`OPTG=5`, `unstruct_release_scope`)**; `BSBT`/`SORDUP` (incl. stationary spherical `SORDUP` & spherical `DIA`) + Cartesian nonstationary `S&L` (`PROPSC=3`); stationary & Cartesian nonstationary full physics (**`GEN3 KOMEN` `IWIND=3`/`IWCAP=1` `DRAG WU`**, `GEN3 WESTH`/`SWIND5`, `IWCAP=7`, `IQUAD=2` DIA, `IQUAD=51/52/53` stationary Cartesian Exact WRT/XNL, `ITRIAD=1/5`, `ISURF=1` + `DISSURF`, `IBOT=1/2/3` + `VARFR`, `ICOND=4` hotstart, `DYNDEP=1` + `ITFRE=1`); stationary Cartesian obstacles (`NUMOBS>0`, `TRTYPE 0/1`, `BSBT`/`SORDUP`) & diffraction (`IDIFFR=1`, `BSBT` only); `parent→nest` & batched `swg-serve`; `FullPhysEngine` inverse bathymetry & `swanout1`-exact ROI extraction. |

**`v3.1.0` option accounting — all `128` discrete values of the `36` SWAN 41.51 numerical switches, `0` gaps:** `59` gpu-validated + `62` gpu-implemented + `7` host-io = `128`.
- **`59` gpu-validated** (`46` explicit `features.yaml` rows + `11` gated-off defaults + `2` implied): run on the GPU in *release* builds, critic-reviewed, `0` bit differences vs serial SWAN 41.51 (`strict` FP: natively measured `[M]` on both `sm_61` and `sm_120` across all `59/59` values).
- **`62` gpu-implemented**: ported and bit-exact in validation, admitted on the GPU only by *validation* builds (`SWG_ADMIT=implemented`); release builds run these options on SWAN 41.51's embedded Fortran solver (fail-closed, never approximated).
- **`7` host-io** (`NSTATC=-1`, `ICOND=0..3`, `BNAUT=0/1`): handled by SWAN's own Fortran front end before/after the solve.
- `gpu-implemented` is **not** `gpu-validated`: never quote `128` as "GPU-validated".

See the full **[Feature Coverage Matrix](https://science-to-gpu.github.io/swan_gpu/feature-matrix/)**, **[Release Policy](https://science-to-gpu.github.io/swan_gpu/release-policy/)**, and **[`CHANGELOG.md`](CHANGELOG.md)** for every SWAN 41.51 switch and release history.

### Release Highlights (`v3.1.0` / `v3.0.0`)

- **Differentiable SWAN Accuracy, Persistent Engine, Ready-Queue Backward & Dual-Card `VARWI`/`LTA`/`B4` Qualification (`v3.1.0`):** Zero forward solver changes (`7+7+2` forward cubins bit-identical on both `sm_61` and `sm_120`; `0 / 5,301,504` replay diffs; `59` gpu-validated + `62` gpu-implemented + `7` host-io = `128`; `SWG_ADJ_ABI_VERSION=1` unchanged with `13` C99 exports, `0` RPATH/PTX/spills, `6/6` sanitizers `0` on both cards, `130+130 UBSan+12` CPU `pybridge` on both hosts). Adds (1) **selective stability-thresholded shift (`r = 0.50`, `dia_implicit`)** $D(r)=\max(0,(\Delta_{\text{raw}}-r|M_{ii}|)/(1+r))$ plus 32-bit DIA frequency indices (`40,000` tested), reducing compact `komen25 K=10` `TM01` bias **`499×`** (`-2.165% -> +0.0043%` Gaussian; `229×`, `0.0087%` uniform) and `westh25 K=15` **`10.4×`** (`-1.488% -> -0.1424%` Gaussian; `5.4×`, `-0.2673%` uniform) while staying stable on `westh25 K=25` (`G4=1.002`), passing compact `G2 <= 1.96e-15` (`sm_61` dev host) / `<= 2.17e-15` (`sm_120` host), bypassing `95.1%–99.3%` of shifted-Thomas solves (`~80%` Haringvliet), and matching `4/4` matched-$K$ pristine serial oracles (`0 / 48,384` diffs, `L2 <= 1.22e-7`) on both `sm_61` and `sm_120` `[M]`; (2) **persistent `SwgAdjEngine` + persistent ready-queue backward (`c=8` Revolve)** collapsing `24,252 -> 483` launches (`50×` fewer) and `27.58 -> 13.98 GB` D2D on `haringvliet01 B=8`, cutting coastal-reef overhead to **`2.12×–3.38×`** C/Py (`s2` `2.13×–3.38×`) on `sm_61` (`6/6` G6 PASS: `haringvliet01 B=8` `6.37×`/`6.27×`, C/Py untaped `0.999×–1.015×` `s2`) and **`3.20×–3.73×`** C/Py (`s2` `3.18×–3.83×`) on `sm_120` (all `6/6` rows `<= 6.76×` vs `ADR-0009` `8.0×`; `haringvliet01 B=8` `s2` `8.32× -> 6.76×`, reverse `-20.1%`, C untaped `868.2 -> 542.9 ms` eliminating `82.7%` of the gap vs `476.2 ms` `s2`, `5/6` under tightened `6.5×/1.05×` bar -> `g6_capi_sm120.json` `passed: false`; `haringvliet01` stays `experimental` due to `PHILIM` non-smoothness); (3) **dual-card `[M]` promotion of spatial `VARWI=1` GPU wind & `ITRIAD=1` `LTA` (incl. `B>1 G=1` fix)** (`9/9` + `ITRIAD=0` negative control, `0` oracle/batch diffs, `max VJP L2 = 1.811e-7`, FD `0.00115%`–`0.134%`) AND **`B4` (`43 PASS / 63 UNSCORED / 0 FAIL`, max `1.613%`)** on BOTH `sm_61` & `sm_120`, plus re-verified `sm_61` synthetic-twin `G5-lite` (`6/6`, `92.2%–96.3%` depth drop, `88.6%–96.5%` held-out `Hs` drop, `0.0` crest error, `2.26×–3.09×` FD wall on `N_p=16`; `sm_120` `[U]`); and (4) bundled release-hygiene & contract fixes (desktop fixture scrub, `+11` exporter telemetry leak guards, `SWGPST`/`-4`/`v2.x & v3.x` contract doc clarifications at `1059/1059` probes, and public-only CI docs guard).
- **GPU-Native Differentiable SWAN (`libswg_adjoint.so` / `AdjointEngine`), Release FP32 CMake Integration & Dual-Arch `sm_61`+`sm_120` Qualification (`v3.0.0`):** Initial release of the separate reverse-mode adjoint shared library built by default in Release FP32 (`libswg_adjoint.so`, `SWG_BUILD_ADJOINT=ON`, `SONAME=libswg_adjoint.so.1`, exact `13` `swg_adj_*` C99 ABI symbols, `0` RPATH/PTX/spills) and lazy-loaded Python `swg_batch.AdjointEngine` (`130/130` CPU `pybridge` + `130/130` UBSan + `12/12` mutants on both hosts) with **`0` forward solver edits** (`7+7+2` forward cubins bit-identical on both `sm_61` and `sm_120`, `0 / 5,301,504` replay diffs vs pinned `bbd80445` on `sm_61` and attested `013bcd2f` on `sm_120`; forward feature matrix unchanged at `59` gpu-validated + `62` gpu-implemented + `7` host-io = `128`). Explicit `mode="discrete"` and `mode="dia_implicit"` (wind + `IQUAD=2` DIA) verified on both GTX 1080 Ti (`sm_61`: **`2.62×–3.44×`** C/Py on coastal reefs, `taped 1.000×–1.001×`) and RTX 5090 (`sm_120`: **`3.31×–3.72×`** C/Py, up to **`4.32×`** internal `s2_cuda`, `taped 0.999×–1.001×`), `44/44` CPU FP64 (dev host) anchor blocks (`352` pairs), `20` repeated/permuted GPU backwards (`0` bit diffs on both cards), `6/6` `compute-sanitizer` (`0` errors on both cards), and `B4` on `sm_61` (`43 PASS / 63 UNSCORED / 0 FAIL`, max `1.613%`, `fetch K=2 HS` `2 PASS` at `0.160%`/`0.607%` + `1 UNSCORED`; historical pre-polish `47/48` `7.70%` note preserved). Synthetic twin 2D reef inversion (`G5-lite`, `sm_61`, noise-free SWAN observations, 16-parameter reef, `6/6` starts) cuts depth RMSE by **`92.3%–96.3%`** and held-out $H_s$ RMSE by **`88.6%–96.4%`** with **`0.0` cell crest error** and `0` bit diffs on cold-verified finalists vs `0/3` starts passing per deck for equal forward-evaluation FD (adjoint also ran `15–21` backward passes and took `2.25×–3.14×` longer wall time on `N_p=16`). Honest scope at `v3.0.0`: `haringvliet01` is `experimental` (`6.44–6.46×` `sm_61`, `4.64–6.89×` `sm_120` C/Py; internal `s2_cuda` `7.96×`/`8.32×` at `B=8` — same `4.03 s` reverse on `sm_120`, lower C/Py ratio due to slower `868.2 ms` vs `483.4 ms` forward denominator), `VARWI` GPU & `LTA` `sm_120` were `[U]` (promoted to `[M]` on both cards in `v3.1.0`), `ift`/`IQUAD=51–53`/`prod`/argmax observables refuse fail-closed, and `torch_op`/`jax_op` carry `FRAMEWORK_VERIFIED=False`.
- **Unstructured Meshes (`OPTG=5`), `GEN3 KOMEN`, 100% Native Dual-Arch `sm_61`+`sm_120` Proof, `v2.x` Stability Contracts & `docker/Dockerfile` (`v2.4.0`):** Promotes `3` explicit rows in `features.yaml` to **`gpu-validated`** (`59` gpu-validated [`46` explicit rows] + `62` gpu-implemented + `7` host-io = `128`, `0` gaps): **unstructured triangular meshes (`grid.type=unstructured`, `OPTG=5` within `unstruct_release_scope`)** and **`GEN3 KOMEN` (`wind.iwind=3`, `whitecapping.iwcap=1`, `DRAG WU`, non-`AGROW`, `IQUAD=2`, `LADDS=0` in `M1-POS`; `IWIND=0+IWCAP=1`, `DRAG FIT`, `AGROW`, `IQUAD=0`, and `XNL × KOMEN` remain fail-closed refused)**. **All `59/59` `gpu-validated` values (`46/46` explicit rows) are now 100% natively measured `[M]` on BOTH `sm_61` (GTX 1080 Ti) AND `sm_120` (RTX 5090, CUDA 13.1, commit `ea4f9f6`, receipts `b23a5191d0cf…` & `5bc43ef548d7…`)** — `29/29` post-flip release promotion decks (`118/118` cross-host files byte-exact vs attested `013bcd2f…` and pinned `bbd80445…`), direct release `swg-serve` (`crc32=b41bc252`) & `batch_fp_tool` (`sha256=df85dded…`), `15/15` `compute-sanitizer` (`0/0/0`), and `4/4` native CUDA 13.1 DSOs with `0` spills / `0` lmem / `0` PTX / `0` release mutants — closing the historical `v2.3.0` `[I]/[U]` `sm_120` caveat. Honest `[M]` speeds on both cards: `GEN3 KOMEN` (`haringvliet01`) `15.69×` wall (`21.2×` solve, `0.996×` vs `WESTH`, `0%` `WESTH` SASS regression) on `sm_61` & `17.24×` wall (`36.30×` solve) on `sm_120`; `OPTG=5` (`f32harin`, `mean_level_width=15.64`) `0.93×` on `sm_61` & `2.35×` wall (`2.47×` solve) on `sm_120`; `S2` obstacles/diffraction `0.34–1.02×` wall on `sm_61` & `1.05–1.06×` wall (`1.26–1.32×`/iter) on `100×100` `N=6` on `sm_120`; hosted `IQUAD=51` (`21×21` `N=6`) `420×` wall (`891×`/iter) on `sm_61` & `128.64×` wall (`656.3×`/iter) on `sm_120`. Ships additive-only `v2.x` stability contract suite (`tests/contracts/test_v2_contracts.py`, `819/819` + live CPU/CUDA), reproducible `docker/Dockerfile` + `docker/README.md`, and `scripts/bench_p1_s2_xnl.py`.
- **Nonstationary Full Physics, Spherical `DIA`/`SORDUP`, Obstacles & Diffraction, `tools/swg-batch`, and Bundled `SWG-VIZ/1` (`v2.3.0`):** Promoted `6` additional explicit rows in `features.yaml` (`init.icond=4`, `depth.dyndep=1`, `propagation.itfre=1`, `propagation.scheme=PROPSC=3`, `obstacles.numobs=>0`, `diffraction.idiffr=1`) + stationary spherical `DIA`/`SORDUP` to **`gpu-validated`** (`56` gpu-validated + `65` gpu-implemented + `7` host-io = `128` at `v2.3.0`), shipped `tools/swg-batch`, and bundled `tools/swg_viz/` (`SWG-VIZ/1`). *(Historical note: `v2.3.0` shipped with measured `sm_61` `[M]`, offline-audited `sm_120` cubins `[M]`, and inferred `[I]` / unmeasured `[U]` `sm_120` parity; in `v2.4.0`, all `6` rows and spherical `DIA`/`SORDUP` were upgraded to native `[M]` on RTX 5090 `sm_120`.)*
- **Bit-exact Exact Nonlinear 4-Wave Physics (`S_nl4` / WRT / XNL, `IQUAD=51/52/53`) promoted to `gpu-validated` (`v2.2.0`):** Zero-global-scratch 2-Ring SMEM architecture (`914,472 B/pt` = `893.0 KiB/pt → 0 B/pt`, `13.5 KiB` SMEM, `64` regs, `0` spills / `0` PTX across `4/4` DSOs on both `sm_61` and `sm_120`, `88,016 B` opt-in SMEM verified natively on `sm_120`) + pre-sweep whole-grid hoisting fused into `M1-POS` (`kSmemMemnl4`). Measured natively on **RTX 5090 (`sm_120` `[M]`):** **`3.537 µs/pt`** (**`7,823×`** per-point vs own-host serial median `27.67 ms/pt`, range `26.63–34.20 ms/pt`, `7,530×` vs fastest trial, **`33.1×`** vs legacy CUDA; `N=100k`: `4.832 µs/pt` 10-trial median, range `3.617–5.204 µs/pt`, E2 `3.586 µs/pt`), **`49.75×`** per `pure_iter` vs legacy GPU S2 (**`65.86 ms/iter`** vs `3.28 s/iter`, `0 / 11,161,116` CUDA-arm diffs, `0` loop allocs); and on **GTX 1080 Ti (`sm_61` `[M]`):** **`36.41 µs/pt`** (**`1,483×`** per-point vs own-host serial `53.99 ms/pt`, **`21.1×`** vs legacy CUDA; `d9b3139`: `36.21 µs/pt`, `39.41×` per `pure_iter`), **`38.96×`** per `pure_iter` vs legacy GPU S2 (`0.396 s/iter`) — `0` bit diffs vs pristine serial Fortran across `14/14` crown decks (`56/56` files on both cards), `11,880` direct Fortran `XNL_MAIN` `.o` words, `21/21` mutants killed, and `0/0/0` `compute-sanitizer` on both cards.
- **Single-source `VERSION` release guard (`v2.1.1`) & `swg-serve` v4 (`v2.1.0`):** Root [`VERSION`](VERSION) single source of truth; SMEM-resident `DISSURF` fast path (`dsxs_fast`, `8.94 s` vs `52.00 s` `5.82×` / `101.48 s` `11.35×` on 16-h `sm_61` `[M]`, `0` bit diffs vs serial `bbd804459840…`); heterogeneous multi-depth/multi-mask `G=B` batching (`0` graph rebuilds, `0` solve-loop allocations); and stream-ordered GPU `POINTS` + `SPECOUT SPEC2D ABS|REL` extraction (`0` byte diffs vs serial). See [`CHANGELOG.md`](CHANGELOG.md) for full details.

---

## Drop-In `swanrun`, Multi-Sea-State Batch CLI (`tools/swg-batch`) & 3D Visualization Bridge (`tools/swg_viz/`)

- **`tools/swg-batch`** *(new in `v2.3.0`; pure Python 3 stdlib)* provides a drop-in SWAN `swanrun` wrapper (`<casename>.swn → INPUT → swangpu → .prt/.erf`), a resumable multi-sea-state batch runner (`run --mode auto|serve|cli` over `--cases-dir`, `--cases-glob`, `--manifest`, or `--template` × `--matrix`, forwarding `SWG_BACKEND` to both `swangpu` and `swg-serve`), and a bitwise output comparator (`compare`, `selftest`). Note that `--mode cli` emits all SWAN deck outputs (`.mat`, `.tab`, `.spc`, `.hot`, `PRINT`), whereas persistent `--mode serve` emits the served `BLOCK` `.mat` outputs via `swg-serve` `run_stage21` for eligible stationary groups.
- **`tools/swg_viz/` (`SWG-VIZ/1`)** *(first landed post-`v2.2.0`, bundled in tagged `v2.3.0`; pure Python 3 stdlib)* converts regular, axis-aligned Cartesian SWAN 41.51 / `SWAN_GPU` `BLOCK` (`LAYOUT 3`) `.mat` outputs (plus optional `SPECOUT SPEC2D` 2D directional spectrum, `INPUT`, and bathymetry) into strict finite `SWG-VIZ/1` JSON and north-up lossless 16-bit/8-bit PNG texture packs (`bathymetry`, `bed_slope`, `hs`, `tp`, circular-safe `dir_sincos`, `breaking` with `qb`/`dissurf`/Iribarren `xi`, `ubot`, and raw `.f32` spectra) with texel-center UVs for **Unreal Engine 5**, **Blender**, **WebGPU / Three.js**, **Unity**, and **Godot**:

```bash
# Drop-in swanrun & resumable multi-sea-state batch CLI
./tools/swg-batch swanrun -input mycase --swangpu ./build/cuda/host/swangpu --fallback none
./tools/swg-batch run --cases-dir ./sea_states --out-dir ./out --mode auto --resume --swangpu ./build/cuda/host/swangpu

# 3D & game-engine visualization bridge (SWG-VIZ/1)
PYTHONPATH=tools python3 -B -m swg_viz export --mat wavefield.mat --input INPUT --out scene.json --textures-dir textures/
PYTHONPATH=tools python3 -B -m swg_viz validate scene.json --textures-dir textures/
```

See the **[User Manual](https://science-to-gpu.github.io/swan_gpu/user-manual/)**, **[Inverse & Nesting Guide](https://science-to-gpu.github.io/swan_gpu/inverse-and-nesting/)**, and **[3D Visualization Bridge Guide](https://science-to-gpu.github.io/swan_gpu/3d-visualization/)** for full CLI flags, contracts, and shader recipes.

---

## Documentation & AI-Agent Discovery

Full searchable documentation (modernized after the official SWAN User Manual) is hosted on GitHub Pages:

- **Full Documentation Site:** **[https://science-to-gpu.github.io/swan_gpu/](https://science-to-gpu.github.io/swan_gpu/)**
  - [Getting Started](https://science-to-gpu.github.io/swan_gpu/getting-started/) · [Validation Suite](https://science-to-gpu.github.io/swan_gpu/validation/) · [Benchmarks & Fidelity](https://science-to-gpu.github.io/swan_gpu/benchmarks/) · [Differentiable SWAN](https://science-to-gpu.github.io/swan_gpu/differentiable-swan/) · [User Manual](https://science-to-gpu.github.io/swan_gpu/user-manual/) · [Feature Matrix](https://science-to-gpu.github.io/swan_gpu/feature-matrix/) · [Inverse & Nesting (`swg-serve`)](https://science-to-gpu.github.io/swan_gpu/inverse-and-nesting/) · [3D Visualization](https://science-to-gpu.github.io/swan_gpu/3d-visualization/) · [Architecture](https://science-to-gpu.github.io/swan_gpu/architecture/) · [Release Policy](https://science-to-gpu.github.io/swan_gpu/release-policy/)

> **Using SWAN_GPU with AI Agents (`llms.txt`)**
> SWAN_GPU ships first-class machine-readable documentation for AI coding and scientific agents:
> - **Compact Index (`llmstxt.org`):** [`https://science-to-gpu.github.io/swan_gpu/llms.txt`](https://science-to-gpu.github.io/swan_gpu/llms.txt)
> - **Full Single-File Digest:** [`https://science-to-gpu.github.io/swan_gpu/llms-full.txt`](https://science-to-gpu.github.io/swan_gpu/llms-full.txt)
> - **AI Agent Operational Guide:** [`https://science-to-gpu.github.io/swan_gpu/ai-agent-guide/`](https://science-to-gpu.github.io/swan_gpu/ai-agent-guide/) — exact CLI flags, `SWG_*` environment variables, `swg_run.jsonl` & `swg-serve` NDJSON schemas, refusal diagnostics, and copy-paste verification recipes.

---

## License & Upstream Attribution

**SWAN_GPU is licensed under the GNU General Public License v3.0 or later ([`GPL-3.0-or-later`](LICENSE)).**

SWAN_GPU is a derivative work of **SWAN (Simulating WAves Nearshore) 41.51**, developed at **Delft University of Technology**:

> SWAN (Simulating WAves Nearshore); a third generation wave model
> Copyright (C) 1993–2024 Delft University of Technology
> Faculty of Civil Engineering and Geosciences, Environmental Fluid Mechanics Section
> P.O. Box 5048, 2600 GA Delft, The Netherlands — <https://swanmodel.sourceforge.io/>

See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE) for full license terms and upstream attribution.
