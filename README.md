# SWAN_GPU — Bit-Exact GPU Acceleration for SWAN 41.51

[![SWAN 41.51 Compatible](https://img.shields.io/badge/SWAN-41.51_Compatible-0284c7?style=flat-square)](https://swanmodel.sourceforge.io/)
[![CUDA sm_61 & sm_120](https://img.shields.io/badge/CUDA-sm__61_%7C_sm__120-059669?style=flat-square)](https://science-to-gpu.github.io/swan_gpu/benchmarks/)
[![Oracle Parity: 0 Bit Diffs](https://img.shields.io/badge/Oracle_Parity-0_Bit_Diffs-10b981?style=flat-square)](https://science-to-gpu.github.io/swan_gpu/benchmarks/#bit-exact-fidelity)
[![License: GPL-3.0-or-later](https://img.shields.io/badge/License-GPL--3.0--or--later-4f46e5?style=flat-square)](LICENSE)
[![Documentation](https://img.shields.io/badge/Docs-GitHub_Pages-0ea5e9?style=flat-square)](https://science-to-gpu.github.io/swan_gpu/)
[![AI Agents: llms.txt](https://img.shields.io/badge/AI_Agents-llms.txt-0f172a?style=flat-square)](https://science-to-gpu.github.io/swan_gpu/llms.txt)

> **How fast is SWAN_GPU, and is it identical to official SWAN 41.51?**
> **13×–29× faster** end-to-end on real coastal domains on a GTX 1080 Ti (**51×–111×** single-run kernel and **up to 1,016×** batched on an RTX 5090), with **0 bit differences (`max |ΔHs| = 0.000000 m`)** against pristine serial SWAN 41.51 — hosted by SWAN's own Fortran front end with a **100% fail-closed feature gate** and **zero runtime compilation**.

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

<sub>\* 6 real Tenerife runs across 4 basins (`h01` parent + `TNF-MART-5` ×3 friction variants + `TNF-LASA-5` + `TNF-MEDA-10`). The 5 child runs were timed on diagnostic copies with `DISSURF` omitted from `BLOCK` pending the final 1-row `kLaddsFixtures` allowlist update before the `v1.0.0` tag (`h01` parent ran verbatim with zero edits, verifying `parent.mat`, `takeoffs.spec`, and `PRINT`; child runs verified `.mat` and `PRINT`). + Madsen (`IBOT=3`) and Collins (`IBOT=2`) spatially variable friction (`VARFR`) ran on the validation build (`SWG_ADMIT=implemented`), passed `sm_61` promotion verification (`0` bit diffs), and are staged for the `v1.0.0` `22→25` validated-row promotion. RTX 5090 (`sm_120`) measurements come from pre-seal development run `82e536b` (strict FP, `0` bit diffs); formal `sm_120` architectural sealing is pending.</sub>

### Operational 12× Nesting & Batched Inverse Bathymetry Throughput

![SWAN_GPU Operational 12x Nesting & Batched Inverse Throughput](docs/site/assets/charts/throughput_batched.svg)

- **Operational `12× parent → nest` (`swg-serve`):** **`11.05 s`** total wall on a single GTX 1080 Ti for **24 distinct-forcing solves** + device-resident `NESTOUT`/`BOUNDNEST1` handoff + **24 bit-exact MAT-5 files** (`64.7×` faster than serial SWAN 41.51; **`13.2×`** faster than a 16-rank CPU MPI baseline of `145.3 s`; `6.92 GB` VRAM; `0` allocations in solve loop).
- **Batched Inverse Bathymetry (`FullPhysEngine`):** **`18.0 s`** (`sm_61`) / **`10.1 s`** (`sm_120` dev) for 64 seabed variants of `FIX-WD-5` (cold + `ICOND=4` warm starts + 11 `swanout1`-exact ROI fields + cold finalist verification), and up to **`28.2 ms/case` (`1,016×` serial)** for `B=64` Canairy Parent on RTX 5090.

---

## Is It Identical to Official SWAN 41.51?

**Yes — bit-for-bit on every strict-FP validated path.** Every GPU routine reproduces the exact serial Gauss–Seidel read versions, operation order, and math of pristine serial SWAN 41.51 (`gfortran -O`, SHA-256 pinned tarball in [`oracle/SHA256SUMS`](oracle/SHA256SUMS)).

![SWAN_GPU Bit-Exact Verification Scorecard](docs/site/assets/charts/fidelity_scorecard.svg)

- **Fail-Closed by Construction:** Before launching any GPU kernel, `libswg` evaluates every reachable option against [`features.yaml`](features.yaml) and the active slice predicate. Unsupported options never silently approximate: by default (`SWG_FALLBACK=cpu`), the run executes SWAN 41.51's embedded Fortran solver seamlessly and records why in `PRINT` and `swg_run.jsonl`; with `SWG_FALLBACK=none`, it aborts explicitly with exit status `-4`.
- **Ahead-of-Time Native SASS Only:** Zero Python, zero JAX, zero runtime PTX JIT (`0` embedded PTX files verified by `cuobjdump -lptx`), `0 B` register spills on both `sm_61` and `sm_120`, and `<= 0.5 s` cold start.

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
scripts/build.sh cuda                # builds libswg_host.so, swg-serve, swg-replay, tests, host/swangpu
```

Or build a self-contained relocatable runtime bundle (`bin/swangpu`, `bin/swg-replay`, `lib/libswg_host.so`):

```bash
scripts/install_runtime.sh build/cuda ./dist/swan_gpu
```

For CPU-only development or ASan/UBSan testing (no GPU required):

```bash
scripts/build.sh cpu --test
```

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

## Current Validation & Release Status (`v1.0.0`)

| Area | Status | Details |
|---|---|---|
| **Stage-1 Operational & Inverse (`v1.0.0`)** | **Validated (`strict`, `sm_61`)** | Regular Cartesian & spherical (`KSPHER=0/1`) grids; `BSBT`/`SORDUP`; stationary full physics (`GEN3 WESTH`/`SWIND5`, `IWCAP=7`, `IQUAD=2` DIA, `ITRIAD=1/5` LTA/DCTA, `ISURF=1`, `IBOT=1` JONSWAP); nonstationary transport (`NSTATC=1`); `parent→nest` `swg-serve`; `FullPhysEngine` inverse bathymetry & `swanout1`-exact ROI extraction. |
| **Spatially Variable Friction (`IBOT=2/3`, `VARFR`)** | **Implemented & `sm_61`-verified** | Collins & Madsen spatially variable friction + `FullPhysEngine::update_friction()` verified `0` bit diffs; staged for `22→25` row promotion. |
| **RTX 5090 (`sm_120`)** | **Pre-seal dev verified** | `0` bit diffs & `0` spills verified in run `82e536b`; formal `sm_120` CP2 seal gates release-build admission (`SWG_VALIDATED_CUDA_ARCHS`). |
| **Full SWAN 41.51 Physics & Grids (`v2.0.0` roadmap)** | **Subroutines verified (`173/173` `.o`)** | Nonstationary full physics (`S&L`, `DYNDEP`, `ICOND=4`), curvilinear (`OPTG=3`), currents (`ICUR=1`), unstructured (`OPTG=5`) upwind DAG, `ST6`, `GEN1–4`, `XNL`, `Ice/Mud/Veg/Bragg/QCM/Diffraction/Obstacles` verified at routine/prep level; automatically route to embedded Fortran fallback until wired & promoted. |

See the full **[Feature Coverage Matrix](https://science-to-gpu.github.io/swan_gpu/feature-matrix/)** and **[Release Policy](https://science-to-gpu.github.io/swan_gpu/release-policy/)** for every SWAN 41.51 switch.

---

## Documentation & AI-Agent Discovery

Full searchable documentation (modernized after the official SWAN User Manual) is hosted on GitHub Pages:

- **Full Documentation Site:** **[https://science-to-gpu.github.io/swan_gpu/](https://science-to-gpu.github.io/swan_gpu/)**
  - [Getting Started](https://science-to-gpu.github.io/swan_gpu/getting-started/) · [Benchmarks & Fidelity](https://science-to-gpu.github.io/swan_gpu/benchmarks/) · [User Manual](https://science-to-gpu.github.io/swan_gpu/user-manual/) · [Feature Matrix](https://science-to-gpu.github.io/swan_gpu/feature-matrix/) · [Inverse & Nesting (`swg-serve`)](https://science-to-gpu.github.io/swan_gpu/inverse-and-nesting/) · [Architecture](https://science-to-gpu.github.io/swan_gpu/architecture/) · [Release Policy](https://science-to-gpu.github.io/swan_gpu/release-policy/)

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
