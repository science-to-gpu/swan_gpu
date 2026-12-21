# SWAN_GPU `v3.1.0` — Bit-Exact GPU Acceleration, Exact 4-Wave Physics, and Differentiable SWAN for SWAN 41.51

!!! info "Upstream Attribution & Non-Affiliation Notice"
    **SWAN (Simulating WAves Nearshore) 41.51** was developed at **Delft University of Technology (TU Delft)** (*Copyright © 1993–2024 Delft University of Technology*, licensed under **GNU GPL-3.0-or-later** — see [`LICENSE`](https://github.com/science-to-gpu/swan_gpu/blob/main/LICENSE) and [`NOTICE`](https://github.com/science-to-gpu/swan_gpu/blob/main/NOTICE)).
    **SWAN_GPU is an independent community GPU port** and is **not affiliated with, endorsed by, or maintained by TU Delft or the official SWAN development team.**

**SWAN_GPU** is an ahead-of-time compiled CUDA C++ core (`libswg`) hosted directly by official **SWAN 41.51**'s Fortran front end — built to make operational coastal wave modeling and inverse seabed optimization **an order of magnitude faster** without ever returning a physically wrong answer.

!!! success "Headline Answer: Speed & Exact Fidelity (`[M]` Measured / `[I]` Serial-Equiv Ratios)"
    - **13×–29× faster end-to-end** on real coastal domains (`GTX 1080 Ti`, `sm_61` release), **49×–164×** persistent `swg-serve` warm solve-only latency (`RTX 5090`, `sm_120` development validation build; hosted `swangpu` hotfiles `5/5` bit-exact), and **up to `1,016×` `[I]`** kernel-only batched (`28.2 ms/case` for `B=64` repeated forcing).
    - **Operational 12× Parent→Nest (`24` MAT-5 outputs):** **`11.05 s`** (`64.7×` `[I]` vs `12×` serial equiv) on `GTX 1080 Ti` and **`3.54 s`** (`202×` `[I]`, `3.12×` cross-host) on `RTX 5090` (development validation build `82e536b`).
    - **Bit-exact against official serial SWAN 41.51:** **`0` bit differences (`max |ΔHs| = 0.000000 m`)** across `14/14` live community validation decks (`52/52` byte-identical files, `144,417,640` float32 words + `1,366` table values).
    - **GPU-Native Differentiable SWAN (`libswg_adjoint.so` / `AdjointEngine`, upgraded in `v3.1.0`):** Exact reverse-mode adjoint sensitivities (`loss.backward()`) through the spectral solver with `0` forward cubin diffs (`7+7+2` bit-identical), selective stability-thresholded shift `r=0.50` (`komen25` bias `499×` to `+0.0043%`), persistent `SwgAdjEngine` + ready-queue backward (`483` vs `24,252` launches), and dual-card `VARWI`/`LTA`/`B4` `[M]`: **`2.12×–3.38×`** (`s2` `2.13×–3.38×`, `sm_61`) and **`3.20×–3.73×`** C/Py (`s2` **`3.18×–3.83×`**, `sm_120`) overhead on coastal reefs; in a **synthetic twin experiment** (noise-free SWAN observations, 16-parameter reef on `sm_61` `[M]`; `sm_120` `[U]`), cuts depth RMSE by **`92.2%–96.3%`** (`0` crest error vs `0/3` equal forward-eval FD; adjoint took `2.26×–3.09×` longer wall time on `N_p=16`). See [Differentiable SWAN](differentiable-swan.md).
    - **100% Fail-Closed:** Unsupported options never guess — they cleanly run SWAN 41.51's embedded Fortran solver (`SWG_FALLBACK=cpu`, `advance_status=1`) or abort GPU dispatch explicitly (`SWG_FALLBACK=none`, `advance_status=-4`).

## Fill the GPU: Peak Batch Parallelism vs Serial SWAN 41.51 `[M]`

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
  filling the card with batched work** (see the [Scaling & Batch Planning Guide](benchmarks.md#scaling-batch-planning)).

!!! note "`v3.1.0` status"
    **`v3.1.0` option accounting — all `128` discrete values of the `36` SWAN 41.51 numerical switches, `0` gaps:** `59` gpu-validated + `62` gpu-implemented + `7` host-io = `128`.
    - **`59` gpu-validated** (`46` explicit `features.yaml` rows + `11` gated-off defaults + `2` implied): run on the GPU in *release* builds, critic-reviewed, `0` bit differences vs serial SWAN 41.51 (`strict` FP: natively measured `[M]` on both `sm_61` and `sm_120` across all `59/59` values).
    - **`62` gpu-implemented**: ported and bit-exact in validation, admitted on the GPU only by *validation* builds (`SWG_ADMIT=implemented`); release builds run these options on SWAN 41.51's embedded Fortran solver (fail-closed, never approximated).
    - **`7` host-io** (`NSTATC=-1`, `ICOND=0..3`, `BNAUT=0/1`): handled by SWAN's own Fortran front end before/after the solve.
    - `gpu-implemented` is **not** `gpu-validated`: never quote `128` as "GPU-validated". See [Release Policy §3](release-policy.md#3-mandatory-validation-gates-before-any-tag) for the native `sm_61` + `sm_120` `[M]` proof across all `59/59` values (`ea4f9f6`, `29/29` promotion decks, `118/118` cross-host files).

!!! tip "New in `v2.2.0` / `v2.3.0` / `v2.4.0` / `v3.0.0` / `v3.1.0` (Differentiable SWAN Thresholded Shift, Persistent Ready-Queue Engine & Dual-Card `VARWI`/`LTA`/`B4`, Unstructured Meshes `OPTG=5`, `GEN3 KOMEN`, 100% Native `sm_120` Proof & Exact 4-Wave WRT/XNL)"
    - **Differentiable SWAN Accuracy, Persistent Engine, Ready-Queue Backward & Dual-Card `VARWI`/`LTA`/`B4` (`v3.1.0`):** Upgrades `libswg_adjoint.so` with `0` forward solver edits (`7+7+2` forward cubins bit-identical on `sm_61` & `sm_120`, `0 / 5,301,504` replay diffs, `SWG_ADJ_ABI_VERSION=1` unchanged with `13` C99 exports, `0` RPATH/PTX/spills, `6/6` sanitizers `0` & `6/6` reuse checks PASS on both cards, `130+130 UBSan+12` CPU `pybridge` on both hosts). Adds selective stability-thresholded shift `r=0.50` (`komen25 K=10` `TM01` bias `499×` to `+0.0043%`, `westh25 K=15` `10.4×` to `-0.1424%`, `G2 <= 1.96e-15`/`2.17e-15` CPU FP64 both hosts; `4/4` GPU matched-$K$ `0/48,384` diffs, `L2 <= 1.22e-7` both cards), persistent `SwgAdjEngine` + ready-queue backward (`483` vs `24,252` launches, `13.98` vs `27.58 GB` D2D on `haringvliet01 B=8`), cutting coastal-reef overhead to **`2.12×–3.38×`** C/Py (`s2` `2.13×–3.38×`, `6/6` G6 PASS on `sm_61`) and **`3.20×–3.73×`** C/Py (`s2` `3.18×–3.83×`, all `6/6 <= 6.76×` on `sm_120`; `5/6` under tightened `6.5×/1.05×` bar -> `g6_capi_sm120.json` `passed: false` on experimental `haringvliet01 B=8` at `s2=6.76×` / C untaped `542.9` vs `476.2 ms` `1.140×`, eliminating `82.7%` of `v3.0.0`'s `+384.8 ms` gap). Promotes spatial `VARWI=1` GPU wind & `ITRIAD=1` `LTA` (`9/9` + negative control, `L2 <= 1.811e-7`) AND `B4` (`43 PASS / 63 UNSCORED / 0 FAIL`, max `1.613%`) to `[M]` on BOTH `sm_61` & `sm_120`, and re-verifies `sm_61` synthetic-twin `G5-lite` (`6/6`, `92.2%–96.3%` depth RMSE drop, `0.0` crest error, `2.26×–3.09×` FD wall on `N_p=16`; `sm_120` `[U]`), alongside `v3.1.0` exporter/fixture hygiene and `1059/1059` `v2.x`/`v3.x` contract doc sync. `haringvliet01` stays `experimental` (`PHILIM` non-smoothness); `44/44` anchors stay CPU FP64 (dev host) `[M]`; `ift`/`IQUAD=51–53`/`prod`/argmax stay refused fail-closed; `torch_op`/`jax_op` stay `FRAMEWORK_VERIFIED=False`. See [Differentiable SWAN](differentiable-swan.md).
    - **GPU-Native Differentiable SWAN (`libswg_adjoint.so` / `AdjointEngine`, `v3.0.0`):** Initial release of the reverse-mode C99/CUDA adjoint library built by default in Release FP32 as a separate library (`SWG_BUILD_ADJOINT=ON`, `SONAME=libswg_adjoint.so.1`, exact `13` `swg_adj_*` exports, `0` RPATH/PTX/spills) and lazy-loaded Python `swg_batch.AdjointEngine` with explicit `discrete` + `dia_implicit` modes and `0` forward edits.
    - **Unstructured Meshes (`OPTG=5`), `GEN3 KOMEN`, 100% Native Dual-Arch `sm_61`+`sm_120` Proof, `v2.x` Stability Contracts & Reproducible Container (`v2.4.0`):** Promotes `3` explicit rows (`grid.type=unstructured`, `wind.iwind=3`, `whitecapping.iwcap=1`) to **`gpu-validated`** (`59` gpu-validated [`46` explicit rows] + `62` gpu-implemented + `7` host-io = `128`, `0` gaps). **All `59/59` `gpu-validated` values are now natively measured `[M]` on BOTH `sm_61` (GTX 1080 Ti) AND `sm_120` (RTX 5090, CUDA 13.1, `ea4f9f6`, receipts `b23a5191d0cf…` & `5bc43ef548d7…`: `29/29` decks, `118/118` cross-host files, `15/15` sanitizers `0/0/0`, `4/4` DSOs `0` spills / `0` PTX)** — closing the historical `v2.3.0` `[I]/[U]` `sm_120` caveat. Honest `[M]` speeds: `GEN3 KOMEN` (`haringvliet01`) `15.69×` wall (`sm_61`) / `17.24×` wall (`36.30×` solve, `sm_120`); `OPTG=5` (`f32harin`, `mean_level_width=15.64`) `0.93×` (`sm_61`, small mesh at `B=1`) / `2.35×` wall (`2.47×` solve, `sm_120`); `S2` obstacles/diffraction `0.34–1.02×` wall (`sm_61`) / `1.05–1.06×` wall on `100×100` `N=6` (`sm_120`); hosted `IQUAD=51` (`21×21` `N=6`) `420×` wall (`891×`/iter, `sm_61`) / `128.64×` wall (`656.3×`/iter, `sm_120`). Adds additive-only `v2.x` contract suite (`tests/contracts/test_v2_contracts.py`, `819/819` + live CPU/CUDA) and `docker/Dockerfile`. See [Benchmarks (`v2.4.0`)](benchmarks.md#v24-dual-arch-benchmarks), [Validation](validation.md#v24-promotions-validation), and [Getting Started (`docker/`)](getting-started.md#docker-container-build).
    - **Nonstationary Full Physics, Spherical `DIA`/`SORDUP`, Obstacles & Diffraction, `tools/swg-batch` & Bundled `SWG-VIZ/1` (`v2.3.0`):** Promoted `6` explicit rows (`init.icond=4`, `depth.dyndep=1`, `propagation.itfre=1`, `propagation.scheme=PROPSC=3`, `obstacles.numobs=>0`, `diffraction.idiffr=1`) + stationary spherical `DIA`/`SORDUP` to **`gpu-validated`** (now upgraded from historical `v2.3.0` `[I]/[U]` `sm_120` scope to 100% native `[M]` on both `sm_61` and `sm_120` in `v2.4.0`), shipped `tools/swg-batch` (`swanrun`, resumable `run --mode auto|serve|cli`, `compare`, `selftest`), and bundled `tools/swg_viz/` (`SWG-VIZ/1`). See [Feature Matrix](feature-matrix.md), [Validation](validation.md), and [User Manual](user-manual.md).
    - **Bit-exact Exact Nonlinear 4-Wave Physics (`S_nl4` / WRT / XNL, `IQUAD=51/52/53`) promoted to `gpu-validated` (`v2.2.0`):** Zero-global-scratch 2-Ring SMEM kernel (`914,472 B/pt` = `893.0 KiB/pt → 0 B/pt`, `13.5 KiB` SMEM, `64` regs, `0` spills / `0` PTX across `4/4` DSOs on both `sm_61` & `sm_120`, `88,016 B` opt-in SMEM verified on `sm_120`) + pre-sweep whole-grid hoisting fused into `M1-POS` (`kSmemMemnl4`). Measured natively on **RTX 5090 (`sm_120` `[M]`):** **`3.537 µs/pt` (`7,823×` per-point vs own-host serial median `27.67 ms/pt`, range `26.63–34.20 ms/pt`, `7,530×` vs fastest trial, `33.1×` vs legacy CUDA; `100k`: `4.832 µs/pt` 10-trial median, range `3.617–5.204 µs/pt`, E2 `3.586 µs/pt`)** and **`49.75×` per `pure_iter` vs legacy GPU S2** (**`65.86 ms/iter`** vs `3.28 s/iter`, `+0.40%` Haringvliet DIA control); and on **GTX 1080 Ti (`sm_61` `[M]`):** **`36.41 µs/pt` (`1,483×` per-point vs own-host serial `53.99 ms/pt`, `21.1×` vs legacy CUDA; `d9b3139`: `36.21 µs/pt`, `39.41×` per `pure_iter`)** and **`38.96×` per `pure_iter` vs legacy GPU S2** (`0.396 s/iter`, `+0.07%` Haringvliet DIA control) — **`0` bit differences** vs pristine serial Fortran across `14/14` crown decks (`56/56` files on both cards), `11,880` direct Fortran `XNL_MAIN` `.o` words (plus `66,240` CUDA-vs-CPU-2Ring words), and `72/72` Haringvliet sweeps, plus `0 / 11,161,116` CUDA-arm E2E parity diffs, `21/21` mutants killed, and `0/0/0` `compute-sanitizer` on both cards. See [Benchmarks (Exact 4-Wave Physics)](benchmarks.md#exact-4wave-xnl) and [Validation (Exact 4-Wave Scorecard)](validation.md#exact-4wave-validation).
    - **SMEM-resident `DISSURF` fast path (`dsxs_fast`) & `swg-serve` v4 (`v2.1.0+`):** Eligible `LADDS=1` `DISSURF` decks run inside `M1PosFast` (`95/94` regs `NoDia`, `96/96` `DIA`, `0` spills — `8.94 s` vs `52.00 s` `5.82×` / `101.48 s` `11.35×` on 16-h `sm_61` `[M]`, `0` bit diffs vs serial `bbd804459840…`), alongside auto-tiled heterogeneous `G=B` multi-depth/mask batching (`0` graph rebuilds, `0` loop allocs) and GPU `POINTS` + `SPECOUT SPEC2D ABS|REL` extraction (`0` byte diffs vs serial). See [Inverse & Nesting (`swg-serve` v4)](inverse-and-nesting.md#swg-serve-v4-heterogeneous-batching) and [`CHANGELOG.md`](https://github.com/science-to-gpu/swan_gpu/blob/main/CHANGELOG.md).

![SWAN_GPU Exact Nonlinear 4-Wave Physics Benchmark](assets/charts/xnl_4wave_speedup.svg)

![Real 2D Coastal Wavefields: Serial SWAN 41.51 vs Release CUDA SWAN_GPU](assets/charts/community_2d_wavefields.svg)

---

## Where to Start

<div class="grid cards" markdown>

-   **Install & Run in 60 Seconds**

    ---

    Fetch SHA-256-verified SWAN 41.51, compile `libswg` + `swangpu`, run your first deck, and confirm bit-exact parity.

    [Getting Started →](getting-started.md)

-   **Community Validation Suite**

    ---

    Real 2D coastal wavefields, `14/14` live TU Delft testbank & coastal decks (`144.42M` float32 words + `1,366` table values, `0` bit diffs), and a live fail-closed safety control.

    [Validation Suite →](validation.md)

-   **Benchmarks & Oracle Fidelity**

    ---

    Measured `[M]` GTX 1080 Ti vs RTX 5090 scaling, operational `12×` nesting (`11.05 s` vs `3.54 s`, `3.12×` cross-host), and `B=1→100` inverse bathymetry throughput.

    [Benchmarks & Fidelity →](benchmarks.md)

-   **SWAN_GPU User Manual**

    ---

    Drop-in `INPUT` workflow, every `SWG_*` environment variable, `swg_run.jsonl` audit records, outputs, and troubleshooting.

    [User Manual →](user-manual.md)

-   **Differentiable SWAN (`libswg_adjoint.so`, `v3.1.0`)**

    ---

    GPU-native reverse-mode adjoint (`AdjointEngine` & 13-symbol C99 ABI) with `0` forward cubin diffs, selective shift `r=0.50`, persistent ready-queue backward, and dual-card `VARWI`/`LTA`/`B4`: `2.12×–3.38×` (`sm_61`) / `3.20×–3.73×` C/Py (`3.18×–3.83×` `s2_cuda`, `sm_120`) on coastal reefs and `92.2%–96.3%` synthetic-twin 2D bathymetry RMSE reduction (`sm_61`).

    [Differentiable SWAN →](differentiable-swan.md)

-   **Feature Coverage Matrix**

    ---

    Exact `v3.1.0` accounting of all `128` option values (`59` gpu-validated + `62` gpu-implemented + `7` host-io) and the path from `gpu-implemented` to `gpu-validated`.

    [Feature Matrix →](feature-matrix.md)

-   **Inverse Bathymetry & Nesting**

    ---

    Persistent `swg-serve` NDJSON server (`load_stage21`/`run_stage21` v4 heterogeneous `G=B` batching + GPU `SPECOUT`, `load_p4`/`run_p4`) and `FullPhysEngine` batched seabed & friction optimization.

    [Inverse & Nesting →](inverse-and-nesting.md)

-   **3D & Game-Engine Visualization (`SWG-VIZ/1`)**

    ---

    Generic Python stdlib bridge (`tools/swg_viz/`) converting SWAN `.mat` + `SPEC2D` outputs into strict JSON and 16-bit PNG texture packs for UE5, Blender, WebGPU, Unity, and Godot.

    [3D Visualization Bridge →](3d-visualization.md)

-   **AI Agent Reference (`llms.txt`)**

    ---

    Structured CLI flags, JSON schemas, refusal diagnostics, and copy-paste recipes tailored for autonomous coding & scientific agents.

    [AI Agent Guide →](ai-agent-guide.md) · [`llms.txt`](llms.txt) · [`llms-full.txt`](llms-full.txt)

</div>

---

## GPU Generation Scaling & Verification Scorecard

![SWAN_GPU Generation Scaling: GTX 1080 Ti vs RTX 5090](assets/charts/gpu_generation_scaling.svg)

![SWAN_GPU Community Validation Scorecard](assets/charts/community_testbank_parity.svg)

---

## Architecture & Memory Discipline

- **Single-Source Ahead-of-Time C++17 / CUDA:** Compiled to native SASS with `nvcc` and `g++` via CMake + Ninja. Zero Python in the solver core, zero JAX, zero runtime PTX JIT (`0` embedded PTX files), `<= 0.5 s` cold start.
- **Exact-Order Level-Scheduled Gauss–Seidel:** Preserves SWAN 41.51's exact serial read versions across all 4 directional sweeps, with zero-spill shared-memory tiling (`0 B` register spill / stack / local memory on `sm_61` and `sm_120`).
- **VRAM-Lean, Zero Loop Allocations:** Single Tenerife coastal basins fit in **`0.05–0.81 GB`** VRAM, a `10^6`-point DCTA worst-case fits in **`6.53 GB`**, and a full `12×` parent→nest operational batch (`24` resident cases) fits in **`6.92 GB`** on an 11 GB GPU with **`0` dynamic allocations** inside the solve loop.

[Read the full Architecture overview →](architecture.md)

---

## License & Upstream Attribution

SWAN_GPU is free software licensed under the **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)**, derived from **SWAN 41.51** (*Copyright © 1993–2024 Delft University of Technology*). See the [Release Policy & Licensing](release-policy.md) page and the repository [`LICENSE`](https://github.com/science-to-gpu/swan_gpu/blob/main/LICENSE) and [`NOTICE`](https://github.com/science-to-gpu/swan_gpu/blob/main/NOTICE) files.
