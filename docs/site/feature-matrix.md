# Feature Coverage Matrix

SWAN_GPU maintains a **machine-verified feature matrix** linking [`features.yaml`](https://github.com/science-to-gpu/swan_gpu/blob/main/features.yaml), the runtime gate (`src/abi/gate.cpp`), and the exhaustive SWAN 41.51 source census ([`docs/FULL_RELEASE_MATRIX.md`](https://github.com/science-to-gpu/swan_gpu/blob/main/docs/FULL_RELEASE_MATRIX.md), covering `128` discrete numerical option values across `36` SWAN 41.51 switches).

!!! info "How Admission Works (Zero Silent Approximations)"
    A solve is admitted to the GPU **only** when:
    1. **Every reachable option row** evaluates to `gpu-validated` (release builds) or `gpu-implemented` (validation builds with `SWG_ADMIT=implemented`), **AND**
    2. **A slice predicate** (`transport_admissible`, `coastal_admissible`, or `m1pos_admissible`) approves the exact combination of options.

    Everything else stays **fail-closed**: it either runs SWAN 41.51's embedded Fortran solver (`SWG_FALLBACK=cpu`) or terminates with status `-4` (`SWG_FALLBACK=none`).

---

## 1. Release Status Overview (`v2.2.0`)

**`v2.2.0` option accounting — all `128` discrete values of the `36` SWAN 41.51 numerical switches, `0` gaps:** `50` gpu-validated + `71` gpu-implemented + `7` host-io = `128`.
- **`50` gpu-validated** (`37` explicit `features.yaml` rows + `11` gated-off defaults + `2` implied): run on the GPU in *release* builds, critic-reviewed, `0` bit differences vs serial SWAN 41.51 (`strict` FP, `sm_61` + `sm_120`).
- **`71` gpu-implemented**: ported and bit-exact in validation, admitted on the GPU only by *validation* builds (`SWG_ADMIT=implemented`); release builds run these options on SWAN 41.51's embedded Fortran solver (fail-closed, never approximated).
- **`7` host-io** (`NSTATC=-1`, `ICOND=0..3`, `BNAUT=0/1`): handled by SWAN's own Fortran front end before/after the solve.
- `gpu-implemented` is **not** `gpu-validated`: never quote `128` as "GPU-validated".

| Status Class | Count (Census of 128 Values) | Meaning |
|---|---:|---|
| **`gpu-validated` (`strict`, `sm_61` + `sm_120`)** | **50** (`37` explicit `features.yaml` rows + `11` gate-off + `2` implied) | Critic-reviewed, bit-exact (`0` bit diffs vs serial SWAN 41.51), admitted in release `swangpu` & `swg-serve`. |
| **`gpu-implemented`** | **71** | Ported and bit-exact in validation (CPU & CUDA); admitted only by validation builds (`SWG_ADMIT=implemented`); release builds run them on the embedded Fortran solver. |
| **`host-io`** | **7** (`NSTATC=-1`, `ICOND=0..3`, `BNAUT=0/1`) | Handled natively by SWAN 41.51's Fortran front end before/after solve dispatch. |
| **`release-1-gap` / `release-2-full`** | **0 / 0** | No unaccounted value remains (`docs/FULL_RELEASE_MATRIX.json`). |

The detailed per-option tables below list the validated rows; the `features.yaml` file is the authority for every row (`108` rows = `37` gpu-validated + `71` gpu-implemented).

---

## 2. Validated GPU Features in `v2.2.0` (`strict` FP, `sm_61` + `sm_120`)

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
| `MODE NONSTATIONARY` (`NSTATC=1`) | `1` | **`gpu-validated`** | Validated for pure transport (`BSBT`, device `SNEXTI` handoff); full-physics nonstationary is `gpu-implemented` in `v2.2.0` (§3) |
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
| `QUAD` Exact WRT / XNL (`IQUAD=51,52,53`) | `51` / `52` / `53` | **`gpu-validated`** | Exact Webb–Resio–Tracy 4-wave interactions (`51` deep, `52` `DSCALE`, `53` finite-depth exact) via zero-global-scratch 2-Ring SMEM + whole-grid hoisting in `M1-POS` (Cartesian stationary `PRECOR`, `FULCIR != 0`, `LADDS=0`, strict Mode 1; dual-card native `sm_61` + `sm_120` `[M]` verified in `v2.2.0`) |
| `TRIAD` LTA (`ITRIAD=1`) | `1` | **`gpu-validated`** | Lumped Triad Approximation (`SWLTA`, Eldeberky biphase `IBIPH=1`) |
| `TRIAD` DCTA (`ITRIAD=5`) | `5` | **`gpu-validated`** | Collinear Decoupled Triad Approximation (`SWDCTA`, `TCOLL=T`, stored or on-the-fly `QTL2`) |
| `BREAKING CONSTANT` (`ISURF=1`) | `1` | **`gpu-validated`** | Battjes–Janssen (`FRABRE`/`SSURF`, constant `gamma`, `IFRSRF=0`, `IDISRF=0`, `EMAX` rescale, `PHILIM`) |
| `FRICTION JONSWAP` (`IBOT=1`) | `1` | **`gpu-validated`** | Uniform JONSWAP bottom friction (`SBOT`) |
| `FRICTION COLLINS` (`IBOT=2`) | `2` | **`gpu-validated`** | Collins bottom friction; promoted (`strict`, `sm_61`; `sm_120` sealed by the `v2.0.0` release slot) |
| `FRICTION MADSEN` (`IBOT=3`) | `3` | **`gpu-validated`** | Madsen bottom friction; promoted (`strict`, `sm_61`; `sm_120` sealed by the `v2.0.0` release slot) |
| Spatially variable friction (`VARFR=1`) | `1` | **`gpu-validated`** | `INPGRID FRICTION` + `FullPhysEngine::update_friction()` (sand vs volcanic reef); promoted (`strict`, `sm_61` and `sm_120`) |
| Dissipation outputs (`LADDS=1`) | Exact fixture sets | **`gpu-validated`** | Registered term sets in `kLaddsFixtures` (`SBOT`, `SBOT+SURF+QUAD`, `WIND+WCAP`, `SURF+QUAD+LTA`, `SURF+QUAD+DCTA`, `SBOT+SURF+WIND+QUAD+DCTA` Cartesian, `SBOT+SURF+WIND+DCTA` spherical BSBT). Unlisted `LADDS=1` combinations fail closed to Fortran. |

---

## 3. `gpu-implemented` Features in `v2.2.0` (Validation Builds Only — Release Builds Fail Closed)

All `71` rows below are ported and bit-exact in validation builds (CPU & CUDA, admitted only with `SWG_ADMIT=implemented`). A release build runs any deck requesting them **seamlessly on SWAN 41.51's embedded Fortran solver** (`SWG_FALLBACK=cpu`) until the row is promoted to `gpu-validated` (row by row, after critic-passed oracle evidence):

| Feature Group | SWAN Switches | Evidence in `v2.2.0` | Status |
|---|---|---|---|
| **Nonstationary Full Physics** | `NSTATC=1` + sources, `PROPSC=3` (S&L), `DYNDEP=1`, `ITFRE=1`, hosted `ICOND=4` | `31/31` + `4/4` bit-exact | **`gpu-implemented`** |
| **Curvilinear Grids & Ambient Currents** | `OPTG=3`, `ICUR=1` | `0 / 83,046,352` bit diffs across 6 decks | **`gpu-implemented`** |
| **Unstructured Triangular Meshes** | `OPTG=5` | Exact 1-ring RAW+WAR upwind DAG (`497/497` tests + `3/3` pinned capsules); live `OPTG=5` validation decks `0` diffs | **`gpu-implemented`** |
| **Extended Wind / Wcap / Breaking / Triads / ST6** | `IGEN=1,2,4`, `IWIND=1..4,8`, `IWCAP=1..5,8`, `IDRAG=2..6`, `ISURF=2,3,4,6,7`, `IFRSRF=1`, `IDISRF=1`, `IQUAD=1,3,4,8`, `ITRIAD=2,3,11`, `IBOT=4,5`, `IBIPH=0,2,3` | Subroutines verified bit-exact vs verbatim SWAN `.o` objects (`108/108` routines, `195/195` CUDA tests, `0` spills) | **`gpu-implemented`** |
| **Special Coastal & Polar Physics** | `IDIFFR=1`, `NUMOBS>0`, `IVEG=1..2`, `IMUD=1`, `IICE=1..6`, `ITURBV=1`, `IBRAG=1..4`, `IQCM=1..2`, `LSETUP=1..2`, `LSRFB=1`, `ONED=1`, `KREPTX=1` | Subroutines verified bit-exact vs verbatim SWAN `.o` objects (`65/65` routines, `146/146` CUDA `0`-ULP tests, `0` spills) | **`gpu-implemented`** |

---

## 4. Machine-Readable Verification

Inspect or verify consistency between `features.yaml` and `src/abi/gate.cpp` at any time:

```bash
python3 -I tests/m1a/check_features.py .
python3 -I tools/matrix_census.py --root . --check
```
