# Benchmarks & Oracle Fidelity

Every number on this page is a **measured `[M]` result** recorded in [`docs/site/data/benchmarks.json`](data/benchmarks.json) from verified runs against **pristine serial SWAN 41.51** (`gfortran -O`, no FMA contraction, tarball SHA-256 `325c229f...`, serial oracle pin `bbd80445...`).

!!! info "Hardware Disclosure"
    - **GTX 1080 Ti (`sm_61`, 28 SMs, 11.71 GB VRAM):** Primary formally validated development GPU (`strict` FP `gpu-validated`).
    - **RTX 5090 (`sm_120`, 170 SMs, 33.66 GB VRAM):** Pre-seal development measurements (`commit 82e536b`, `strict` FP, `0` bit diffs, `0` spills); formal `sm_120` CP2 architectural sealing is scheduled prior to flipping `sm_120` into default `SWG_VALIDATED_CUDA_ARCHS`.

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

<sub>\* 6 real Tenerife runs spanning 4 coastal basins (`h01` parent + `TNF-MART-5` ×3 friction models + `TNF-LASA-5` + `TNF-MEDA-10`). The 5 child runs were timed on diagnostic copies with `DISSURF` omitted from `BLOCK` pending the final 1-row `kLaddsFixtures` allowlist update before the `v1.0.0` tag (`h01` parent ran verbatim with zero edits, verifying `.mat`, `.spec`, and `PRINT`; child runs verified `.mat` and `PRINT`). + Madsen (`IBOT=3`) and Collins (`IBOT=2`) spatially variable friction (`VARFR`) ran on the validation build (`SWG_ADMIT=implemented`), passed `sm_61` promotion verification (`0` bit diffs), and are staged for the `v1.0.0` `22→25` validated-row promotion.</sub>

### Canonical Full-Physics Kernel (`B=1`, Strict FP)

Standalone `m1pos_bench` strict-FP solve times vs pristine serial SWAN 41.51 (`GTX 1080 Ti` official paired `N=10` AB/BA idle-GPU gate `33c926b`; `RTX 5090` pre-seal dev `82e536b`):

| Benchmark | Active Points & Bins | Serial SWAN 41.51 | GTX 1080 Ti (`sm_61`) | RTX 5090 (`sm_120` dev) | Exact AC2 CRC-32 |
|---|---|---:|---:|---:|---|
| **Canairy Parent** (`NoDia`) | `47,981` pts, `36×31`, 4 iters | `28.645 s` | **`0.616 s` (`46.5×`)** | **`0.258 s` (`111.1×`)** | `b5c34653` (0 diffs) |
| **Canairy Nest** (`NoDia`) | `49,482` pts, `36×31`, 4 iters | `30.928 s` | **`0.704 s` (`43.9×`)** | **`0.287 s` (`107.7×`)** | `5c8229b7` (0 diffs) |
| **Haringvliet01** (full DIA) | `5,165` pts, `36×32`, 18 iters | `20.794 s` | **`0.915 s` (`22.7×`)** | **`0.407 s` (`51.1×`)** | `d1817753` (0 diffs) |

---

## 2. Operational 12× Nesting & Batched Inverse Bathymetry Throughput

![SWAN_GPU Batched Throughput](assets/charts/throughput_batched.svg)

| Workload | Cases | Serial Equiv. | GTX 1080 Ti (`sm_61`) | RTX 5090 (`sm_120` dev) | Parity & Memory |
|---|---:|---:|---:|---:|---|
| **Operational 12× Nesting (`swg-serve`)** | `24` (`12` pairs) | `714.9 s` (`145.3 s` 16-MPI) | **`11.05 s`** (`460 ms/solve`, **`64.7×`**) | — | `24/24` MAT-5s, `0 / 12.89M` diffs, `6.92 GB` VRAM, allocs `13/13/13` |
| **Canairy Parent `B=64` (`NoDia`)** | `64` | `1,833.3 s` | — | **`1.804 s`** (**`28.2 ms/case`**, **`1,016×`**) | `64/64` exact CRC `b5c34653`, `14.24 GB` arena |
| **Canairy Parent `B=8` (8 distinct winds)** | `8` | `229.2 s` | **`3.238 s`** (`405 ms/case`, **`70.8×`**) | **`0.709 s`** (`89 ms/case`, **`323×`**) | `8/8` unique bit-exact CRCs |
| **Haringvliet01 `B=8` (8 distinct winds, DIA)** | `8` | `166.4 s` | **`2.431 s`** (`304 ms/case`, **`68.4×`**) | **`0.932 s`** (`116 ms/case`, **`178×`**) | `8/8` unique bit-exact CRCs |
| **Inverse `FIX-WD-5 B=64`** (full workflow) | `64` beds | `453.0 s` | **`18.01 s`** (`10.72 s` cold, `25.2×`) | **`10.10 s`**\* (`1.77 s` cold, `44.8×`) | `0/30` anchor diffs (`11.55M` words), `2/2` cold finalists |
| **Inverse `TNF-MART-5 B=100`** (full workflow) | `100` beds (`45.5k` pts) | `6,627.2 s` | **`134.47 s`** (`92.16 s` cold, `49.3×`) | **`101.94 s`**\* (`21.99 s` cold, `65.0×`) | `0/30` anchor diffs (`102.63M` words), `2/2` cold finalists |

<sub>\* Note: Both pre-seal RTX 5090 inverse runs (`FIX-WD-5` `10.10 s` and `TNF-MART-5` `101.94 s` wall / `21.99 s` GPU cold solve, commit `82e536b`) predate the `m2-inverse-fast` (`#37`) `3→1` host-RAM AC2 copy and wave-sizing optimization that reduced `sm_61` `TNF-MART-5 B=100` from `8` waves (`241.2 s`) to `3` waves (`134.5 s`).</sub>

### Operational P4 `12× Parent → Nest` Time Breakdown (`GTX 1080 Ti`, `11.046 s`)

Inside persistent release `swg-serve` (`graph/hybrid`, `parent_tile=12`, `nest_tile=12`):

- **12× Parent GPU solve:** `4.630 s`
- **12× Parent post-processing + device `NESTOUT` extract + `BOUNDNEST1` apply:** `0.853 s`
- **12× Nest GPU solve:** `4.709 s`
- **12× Nest `swanout1`-exact GPU ROI extraction:** `0.844 s`
- **24 MAT-5 atomic disk writes:** `0.010 s`
- **Total timed wall:** **`11.046 s`** (`≤ 15.0 s` target, `0` late device allocations, `compute-sanitizer memcheck`: `0 errors`).

---

## 3. Bit-Exact Fidelity Scorecard {#bit-exact-fidelity}

![SWAN_GPU Bit-Exact Fidelity Scorecard](assets/charts/fidelity_scorecard.svg)

Why is SWAN_GPU able to match serial SWAN 41.51 down to the last bit on strict-FP paths?

1. **Exact serial read versions:** Our wavefront / ready-queue scheduler guarantees every grid point reads the exact same neighbor values `(AC2, JHS)` that serial SWAN's 4-sweep Gauss–Seidel loop reads.
2. **Exact operation order & no FMA contraction:** Strict builds compile CUDA kernels with `--fmad=false` and explicit rounding primitives, matching `gfortran -O` (which emits zero FMA instructions in the reference oracle).
3. **Bit-exact elementary math (`src/math/strict.h`):** Device transcendental functions match the pinned reference `libm` across the full input domain (`0` diffs across billions of tested values; `0` ULP across `146/146` special-physics CUDA tests).
4. **No silent relaxed-precision mode in `v1.0.0`:** Experimental `prod` FP optimizations achieved `< 1.15×` gain over our already-optimized `strict` kernels (`1.06×–1.14×` on `sm_61`/`sm_120`), because optimized strict kernels are latency/dependency-bound rather than transcendental-bound. Therefore, `prod` is explicitly parked behind the fail-closed admission cap (`kValidatedCap`), and `v1.0.0` ships **100% strict bit-exact FP**.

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

All 4 SVG & PNG charts on this site are deterministically generated from [`docs/site/data/benchmarks.json`](data/benchmarks.json) using standard-library Python only:

```bash
python3 -I docs/site/scripts/generate_charts.py
python3 -I docs/site/scripts/check_docs.py
```
