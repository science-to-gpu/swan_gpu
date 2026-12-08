# Feature Coverage Matrix

SWAN_GPU maintains a **machine-verified feature matrix** linking [`features.yaml`](https://github.com/science-to-gpu/swan_gpu/blob/main/features.yaml), the runtime gate (`src/abi/gate.cpp`), and the exhaustive SWAN 41.51 source census ([`docs/FULL_RELEASE_MATRIX.md`](https://github.com/science-to-gpu/swan_gpu/blob/main/docs/FULL_RELEASE_MATRIX.md), covering `128` discrete numerical option values across `36` SWAN 41.51 switches).

!!! info "How Admission Works (Zero Silent Approximations)"
    A solve is admitted to the GPU **only** when:
    1. **Every reachable option row** evaluates to `gpu-validated` (release builds) or `gpu-implemented` (validation builds with `SWG_ADMIT=implemented`), **AND**
    2. **A slice predicate** (`transport_admissible`, `coastal_admissible`, or `m1pos_admissible`) approves the exact combination of options.

    Everything else stays **fail-closed**: it either runs SWAN 41.51's embedded Fortran solver (`SWG_FALLBACK=cpu`) or terminates with status `-4` (`SWG_FALLBACK=none`).

---

## 1. Release Status Overview

| Status Class | Count (Census of 128 Values) | Meaning |
|---|---:|---|
| **`gpu-validated` (`v1.0.0`, `strict`, `sm_61`)** | **44** (`22` explicit `features.yaml` rows + `11` gate-off + `9` slice + `2` implied) | Critic-reviewed, bit-exact (`0` bit diffs vs serial SWAN 41.51), admitted in release `swangpu` & `swg-serve`. |
| **`gpu-implemented` (staged for `v1.0.0` / `v1.x`)** | **3** (`IBOT=2` Collins, `IBOT=3` Madsen, `VARFR=1`) | Bit-exact on CPU & CUDA (`sm_61` + `sm_120`); admitted in validation builds (`SWG_ADMIT=implemented`), queued for `22→25` row promotion. |
| **`host-io`** | **7** (`NSTATC=-1`, `ICOND=0..3`, `BNAUT=0/1`) | Handled natively by SWAN 41.51's Fortran front end before/after solve dispatch. |
| **`release-1-gap` (`v1.x`)** | **4** (`NSTATC=1` full physics: `PROPSC=3` S&L, `DYNDEP=1`, active `ITFRE=1`, hosted `ICOND=4`) | Final Release-1 nonstationary full-physics wave (already `31/31` + `4/4` bit-exact in active validation). |
| **`release-2-full` (`v2.0.0`)** | **70** | Full SWAN 41.51 physics & grid pack: `173/173` physics subroutines (`0` diffs vs `.o` oracle), curvilinear (`OPTG=3`) + currents (`ICUR=1`) (`0/83.05M` diffs), and unstructured (`OPTG=5`) upwind DAG (`497/497`) are landed in `src/` and awaiting full end-to-end wiring & row promotion. |

---

## 2. Validated GPU Features in `v1.0.0` (`strict` FP, `sm_61`)

### Grids & Coordinate Systems

| SWAN Option | Value | Status | Slice / Notes |
|---|---|---|---|
| `CGRID REGULAR` (`OPTG=1`) | `regular` | **`gpu-validated`** | 2-D structured regular grids (including non-zero rotation `alpc` in hosted runs; `alpc=0` required in `FullPhysEngine` inverse ABI) |
| `COORD CARTESIAN` (`KSPHER=0`) | `0` | **`gpu-validated`** | Cartesian meters (`m1a-transport`, `m1b-coastal-core`, `m1b-m1pos-integrate`) |
| `COORD SPHERICAL` (`KSPHER=1`) | `1` | **`gpu-validated`** | Spherical `CCM` with `COSLAT`/`DSPHER` (`BSBT`, `IQUAD=0`, e.g. Canairy/Tenerife parent & nest) |
| `MODE TWODIMENSIONAL` (`ONED=0`) | `0` | **`gpu-validated`** | Full 2-D computational grids |
| Non-repeating X (`KREPTX=0`) | `0` | **`gpu-validated`** | Standard open/coastal domain |

### Modes & Propagation Schemes

| SWAN Option | Value | Status | Notes |
|---|---|---|---|
| `MODE STATIONARY` (`NSTATC=0`) | `0` | **`gpu-validated`** | Full physics (`M1-POS`), coastal, and transport slices |
| `MODE NONSTATIONARY` (`NSTATC=1`) | `1` | **`gpu-validated`** | Validated for pure transport (`BSBT`, device `SNEXTI` handoff); full-physics nonstationary in `v1.x` |
| `PROP BSBT` (`PROPSC=1`) | `PROPSC=1` | **`gpu-validated`** | Stationary & nonstationary transport; stationary Cartesian & spherical full physics |
| `PROP SORDUP` (`PROPSC=2`) | `PROPSC=2` | **`gpu-validated`** | Stationary Cartesian transport & full physics (with SWAN's exact boundary/dry downgrades) |
| Depth refraction (`IREFR=1`) | `1` | **`gpu-validated`** | Exact SWAN refraction (`SPROSD`) |
| `OFF SOURCES` (`OFFSRC=1`) | `0` / `1` | **`gpu-validated`** | Transport-only solves |

### Physics Source & Sink Terms

| SWAN Command / Switch | Value | Status | Implementation & Notes |
|---|---|---|---|
| `GEN3 WESTH` (`IWIND=5`, `IDRAG=1`) | `5` | **`gpu-validated`** | Yan / Westhuysen wind input (`SWIND5`), uniform or spatially varying (`VARWI`), exact `PRECOR` iteration-1 first-guess overrides |
| `WCAP` Westhuysen (`IWCAP=7`) | `7` | **`gpu-validated`** | Frozen-`P` Westhuysen whitecapping (`SWCAP`) |
| `QUAD` DIA (`IQUAD=2`) | `2` | **`gpu-validated`** | Consolidated Discrete Interaction Approximation (`SWSNL2`, Cartesian grids, `MSC >= 4`) |
| `TRIAD` LTA (`ITRIAD=1`) | `1` | **`gpu-validated`** | Lumped Triad Approximation (`SWLTA`, Eldeberky biphase `IBIPH=1`) |
| `TRIAD` DCTA (`ITRIAD=5`) | `5` | **`gpu-validated`** | Collinear Decoupled Triad Approximation (`SWDCTA`, `TCOLL=T`, stored or on-the-fly `QTL2`) |
| `BREAKING CONSTANT` (`ISURF=1`) | `1` | **`gpu-validated`** | Battjes–Janssen (`FRABRE`/`SSURF`, constant `gamma`, `IFRSRF=0`, `IDISRF=0`, `EMAX` rescale, `PHILIM`) |
| `FRICTION JONSWAP` (`IBOT=1`) | `1` | **`gpu-validated`** | Uniform JONSWAP bottom friction (`SBOT`) |
| `FRICTION COLLINS` (`IBOT=2`) | `2` | **`gpu-implemented`** | Bit-exact on `sm_61` & `sm_120`; staged for `v1.0.0` `22→25` row promotion |
| `FRICTION MADSEN` (`IBOT=3`) | `3` | **`gpu-implemented`** | Bit-exact on `sm_61` & `sm_120`; staged for `v1.0.0` `22→25` row promotion |
| Spatially variable friction (`VARFR=1`) | `1` | **`gpu-implemented`** | `INPGRID FRICTION` + `FullPhysEngine::update_friction()` (sand vs volcanic reef); staged for promotion |
| Dissipation outputs (`LADDS=1`) | Exact fixture sets | **`gpu-validated`** | Registered term sets in `kLaddsFixtures` (`SBOT`, `SBOT+SURF+QUAD`, `WIND+WCAP`, `SURF+QUAD+LTA`, `SURF+QUAD+DCTA`, `SBOT+SURF+WIND+QUAD+DCTA` Cartesian, `SBOT+SURF+WIND+DCTA` spherical BSBT). Unlisted `LADDS=1` combinations fail closed to Fortran. |

---

## 3. Roadmap Features (`v1.x` & `v2.0.0` — Automatically Fail Closed Today)

Any SWAN deck requesting the features below runs **seamlessly on SWAN 41.51's embedded Fortran solver** (`SWG_FALLBACK=cpu`) until promoted to `gpu-validated`:

| Feature Group | SWAN Switches | Current Codebase State | Target Release |
|---|---|---|---|
| **Nonstationary Full Physics** | `NSTATC=1` + sources, `PROPSC=3` (S&L), `DYNDEP=1`, `ITFRE=1`, hosted `ICOND=4` | Active final validation (`31/31` + `4/4` bit-exact) | **`v1.x`** |
| **Curvilinear Grids & Ambient Currents** | `OPTG=3`, `ICUR=1` | Prep & physics kernels landed (`0 / 83,046,352` bit diffs across 6 decks); full sweep wiring next | **`v2.0.0`** |
| **Unstructured Triangular Meshes** | `OPTG=5` | Exact 1-ring RAW+WAR upwind DAG landed (`497/497` tests + `3/3` pinned capsules); GPU executor next | **`v2.0.0`** |
| **Extended Wind / Wcap / Breaking / Triads / ST6** | `GEN1`/`GEN2`, `IWIND=1..4,8`, `IWCAP=1..5,8`, `IDRAG=2..6`, `ISURF=2..7`, `IQUAD=1,3,4,8,51..53`, `ITRIAD=2,3,11`, `IBOT=4,5`, `IBIPH=0,2,3` | Subroutines verified bit-exact vs verbatim SWAN `.o` objects (`108/108` routines, `195/195` CUDA tests, `0` spills) | **`v2.0.0`** |
| **Special Coastal & Polar Physics** | `IDIFFR=1`, `NUMOBS>0`, `IVEG=1..2`, `IMUD=1`, `IICE=1..6`, `ITURBV=1`, `IBRAG=1..4`, `IQCM=1..2`, `LSETUP=1..2`, `LSRFB=1`, `ONED=1`, `KREPTX=1` | Subroutines verified bit-exact vs verbatim SWAN `.o` objects (`65/65` routines, `146/146` CUDA `0`-ULP tests, `0` spills) | **`v2.0.0`** |

---

## 4. Machine-Readable Verification

Inspect or verify consistency between `features.yaml` and `src/abi/gate.cpp` at any time:

```bash
python3 -I tests/m1a/check_features.py .
python3 -I tools/matrix_census.py --root . --check
```
