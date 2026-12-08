# SWAN_GPU — Bit-Exact GPU Port of SWAN 41.51

**SWAN_GPU** is an ahead-of-time compiled CUDA C++ core (`libswg`) hosted directly by official **SWAN 41.51**'s Fortran front end — built to make operational coastal wave modeling and inverse seabed optimization **an order of magnitude faster** without ever returning a physically wrong answer.

!!! success "Headline Answer: Speed & Exact Fidelity (`[M]` Measured)"
    - **13×–29× faster end-to-end** on real coastal domains (`GTX 1080 Ti`, `sm_61`), **51×–111×** on canonical single-run full-physics kernels (`RTX 5090`, `sm_120` dev), and **up to 1,016×** batched (`28.2 ms/case` for `B=64`).
    - **Operational 12× Parent→Nest (`24` MAT-5 outputs):** **`11.05 s`** on a single `GTX 1080 Ti` (`64.7×` faster than serial SWAN 41.51; **`13.2×`** faster than 16-rank CPU MPI).
    - **Bit-exact against official serial SWAN 41.51:** **`0` bit differences (`max |ΔHs| = 0.000000 m`)** on every strict-FP validated path.
    - **100% Fail-Closed:** Unsupported options never guess — they cleanly run SWAN 41.51's embedded Fortran solver (`SWG_FALLBACK=cpu`) or abort explicitly (`SWG_FALLBACK=none`).

![SWAN_GPU Single-Run Speedup vs Pristine Serial SWAN 41.51](assets/charts/speedup_single_run.svg)

---

## Where to Start

<div class="grid cards" markdown>

-   **Install & Run in 60 Seconds**

    ---

    Fetch SHA-256-verified SWAN 41.51, compile `libswg` + `swangpu`, run your first deck, and confirm bit-exact parity.

    [Getting Started →](getting-started.md)

-   **Benchmarks & Oracle Fidelity**

    ---

    Every measured `[M]` speedup, operational `12×` nesting timing, VRAM profile, and bit-exact verification scorecard.

    [Benchmarks & Fidelity →](benchmarks.md)

-   **SWAN_GPU User Manual**

    ---

    Drop-in `INPUT` workflow, every `SWG_*` environment variable, `swg_run.jsonl` audit records, outputs, and troubleshooting.

    [User Manual →](user-manual.md)

-   **Feature Coverage Matrix**

    ---

    Exact breakdown of `v1.0.0` `gpu-validated` operational features, `gpu-implemented` rows, and the `v2.0.0` full-release roadmap.

    [Feature Matrix →](feature-matrix.md)

-   **Inverse Bathymetry & Nesting**

    ---

    Persistent `swg-serve` NDJSON server (`load_p4`/`run_p4`) and `FullPhysEngine` batched seabed & friction optimization.

    [Inverse & Nesting →](inverse-and-nesting.md)

-   **AI Agent Reference (`llms.txt`)**

    ---

    Structured CLI flags, JSON schemas, refusal diagnostics, and copy-paste recipes tailored for autonomous coding & scientific agents.

    [AI Agent Guide →](ai-agent-guide.md) · [`llms.txt`](llms.txt) · [`llms-full.txt`](llms-full.txt)

</div>

---

## Bit-Exact Verification Scorecard

![SWAN_GPU Bit-Exact Verification Scorecard](assets/charts/fidelity_scorecard.svg)

---

## Architecture & Memory Discipline

- **Single-Source Ahead-of-Time C++17 / CUDA:** Compiled to native SASS with `nvcc` and `g++` via CMake + Ninja. Zero Python in the solver core, zero JAX, zero runtime PTX JIT (`0` embedded PTX files), `<= 0.5 s` cold start.
- **Exact-Order Level-Scheduled Gauss–Seidel:** Preserves SWAN 41.51's exact serial read versions across all 4 directional sweeps, with zero-spill shared-memory tiling (`0 B` register spill / stack / local memory on `sm_61` and `sm_120`).
- **VRAM-Lean, Zero Loop Allocations:** Single Tenerife coastal basins fit in **`0.05–0.81 GB`** VRAM, a `10^6`-point DCTA worst-case fits in **`6.53 GB`**, and a full `12×` parent→nest operational batch (`24` resident cases) fits in **`6.92 GB`** on an 11 GB GPU with **`0` dynamic allocations** inside the solve loop.

[Read the full Architecture overview →](architecture.md)

---

## License & Upstream Attribution

SWAN_GPU is free software licensed under the **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)**, derived from **SWAN 41.51** (*Copyright © 1993–2024 Delft University of Technology*). See the [Release Policy & Licensing](release-policy.md) page and the repository [`LICENSE`](https://github.com/science-to-gpu/swan_gpu/blob/main/LICENSE) and [`NOTICE`](https://github.com/science-to-gpu/swan_gpu/blob/main/NOTICE) files.
