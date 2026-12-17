# Feature Coverage Matrix

SWAN_GPU maintains a **machine-verified feature matrix** linking [`features.yaml`](https://github.com/science-to-gpu/swan_gpu/blob/main/features.yaml), the runtime gate (`src/abi/gate.cpp`), and the exhaustive SWAN 41.51 source census ([`docs/FULL_RELEASE_MATRIX.md`](https://github.com/science-to-gpu/swan_gpu/blob/main/docs/FULL_RELEASE_MATRIX.md), covering `128` discrete numerical option values across `36` SWAN 41.51 switches).

!!! info "How Admission Works (Zero Silent Approximations)"
    A solve is admitted to the GPU **only** when:
    1. **Every reachable option row** evaluates to `gpu-validated` (release builds) or `gpu-implemented` (validation builds with `SWG_ADMIT=implemented`), **AND**
    2. **A slice predicate** (`transport_admissible`, `coastal_admissible`, `m1pos_admissible`, or `s2_release_scope`) approves the exact combination of options.

    Everything else stays **fail-closed**: it either runs SWAN 41.51's embedded Fortran solver (`SWG_FALLBACK=cpu`) or terminates with status `-4` (`SWG_FALLBACK=none`).

---

## 1. Release Status Overview (`v2.3.0`)

**`v2.3.0` option accounting — all `128` discrete values of the `36` SWAN 41.51 numerical switches, `0` gaps:** `56` gpu-validated + `65` gpu-implemented + `7` host-io = `128`.
- **`56` gpu-validated** (`43` explicit `features.yaml` rows + `11` gated-off defaults + `2` implied): run on the GPU in *release* builds, critic-reviewed, `0` bit differences vs serial SWAN 41.51 (`strict` FP: `sm_61` `[M]` for all `56`; `sm_120` `[M]` for the `50` `v2.0`/`v2.2` values, `[I]` inferred / `[U]` native for the `6` newly promoted `v2.3.0` rows).
- **`65` gpu-implemented**: ported and bit-exact in validation, admitted on the GPU only by *validation* builds (`SWG_ADMIT=implemented`); release builds run these options on SWAN 41.51's embedded Fortran solver (fail-closed, never approximated).
- **`7` host-io** (`NSTATC=-1`, `ICOND=0..3`, `BNAUT=0/1`): handled by SWAN's own Fortran front end before/after the solve.
- `gpu-implemented` is **not** `gpu-validated`: never quote `128` as "GPU-validated".

!!! info "`v2.3.0` Architecture Evidence Scope (`sm_61` vs `sm_120`)"
    Historical `v2.0.0` (hero batch scaling & `456/456` release slot) and `v2.2.0` (Exact 4-Wave WRT/XNL `IQUAD=51/52/53`) proofs were measured natively on both `sm_61` and `sm_120` `[M]`. For the `6` newly promoted `v2.3.0` rows (`init.icond=4`, `depth.dyndep=1`, `propagation.itfre=1`, `propagation.scheme=PROPSC=3`, `obstacles.numobs=>0`, `diffraction.idiffr=1`) and stationary spherical `DIA`/`SORDUP`: Strict `sm_61` parity against pristine serial SWAN 41.51 was measured `[M]`. The `sm_120` cubins were compiled and inspected offline `[M]` (`0` spills, `0` PTX). Parity for the newly admitted `v2.3.0` combinations on RTX 5090 (`sm_120`) is inferred `[I]` under SWAN_GPU's strict-IEEE-754 architecture-independent release policy (no architecture-sensitive device-kernel changes relative to the sealed `sm_120` baseline: only the S2 obstacle `MSGERR` counter in `s2_point.h`/`s2_model.h`, strict `--fmad=false` PTX audited on `sm_61` and `sm_120`, `0` spills; see [Release Policy §3](release-policy.md#3-mandatory-validation-gates-before-any-tag)). Native `v2.3.0` execution of those newly admitted combinations on RTX 5090 is unmeasured `[U]`.

| Status Class | Count (Census of 128 Values) | Meaning |
|---|---:|---|
| **`gpu-validated` (`strict`: `sm_61` `[M]`, `sm_120` `50` `[M]` / `6` `[I]`)** | **56** (`43` explicit `features.yaml` rows + `11` gate-off + `2` implied) | Critic-reviewed, bit-exact (`0` bit diffs vs serial SWAN 41.51), admitted in release `swangpu` & `swg-serve`. |
| **`gpu-implemented`** | **65** | Ported and bit-exact in validation (CPU & CUDA); admitted only by validation builds (`SWG_ADMIT=implemented`); release builds run them on the embedded Fortran solver. |
| **`host-io`** | **7** (`NSTATC=-1`, `ICOND=0..3`, `BNAUT=0/1`) | Handled natively by SWAN 41.51's Fortran front end before/after solve dispatch. |
| **`release-1-gap` / `release-2-full`** | **0 / 0** | No unaccounted value remains (`docs/FULL_RELEASE_MATRIX.json`). |

The detailed per-option tables below list the validated rows; the `features.yaml` file is the authority for every row (`108` rows = `43` gpu-validated + `65` gpu-implemented).

---

## 2. Validated GPU Features in `v2.3.0` (`strict` FP, `sm_61` + `sm_120`)

### Grids & Coordinate Systems

| SWAN Option | Value | Status | Slice / Notes |
|---|---|---|---|
| `CGRID REGULAR` (`OPTG=1`) | `regular` | **`gpu-validated`** | 2-D structured regular grids (including non-zero rotation `alpc` in hosted M1-POS runs; `alpc=0` required in `FullPhysEngine` inverse ABI and `s2_release_scope`) |
| `COORD CARTESIAN` (`KSPHER=0`) | `0` | **`gpu-validated`** | Cartesian meters (`m1a-transport`, `m1b-coastal-core`, `m1b-m1pos-integrate`, `stage2-s2-structured`) |
| `COORD SPHERICAL` (`KSPHER=1`) | `1` | **`gpu-validated`** | Stationary spherical `CCM` with `COSLAT`/`DSPHER` (`BSBT` & `SORDUP`, `IQUAD=0` or `IQUAD=2` DIA; spherical `IQUAD=51/52/53` XNL, `PROPSC=3` S&L, nonstationary / `DYNDEP`, and spherical `S2` obstacles/diffraction remain refused fail-closed) |
| `MODE TWODIMENSIONAL` (`ONED=0`) | `0` | **`gpu-validated`** | Full 2-D computational grids |
| Non-repeating X (`KREPTX=0`) | `0` | **`gpu-validated`** | Standard open/coastal domain |

### Modes, Initialization, Dynamic Depth & Propagation Schemes

| SWAN Option | Value | Status | Notes |
|---|---|---|---|
| `MODE STATIONARY` (`NSTATC=0`) | `0` | **`gpu-validated`** | Full physics (`M1-POS`), coastal, transport, and `S2` obstacle/diffraction slices |
| `MODE NONSTATIONARY` (`NSTATC=1`) | `1` | **`gpu-validated`** | Pure transport (`BSBT`, device `SNEXTI` handoff) and Cartesian nonstationary full physics (`PROPSC=1` BSBT & `PROPSC=3` S&L, non-XNL) are `gpu-validated` in `v2.3.0`; nonstationary `IQUAD=51/52/53` XNL and nonstationary `S2` remain `gpu-implemented` (§3) |
| `INIT HOTSTART` (`ICOND=4`) | `4` | **`gpu-validated`** | Stationary & nonstationary hotstart continuation (non-XNL `M1-POS`; `IQUAD=51/52/53 × ICOND=4` and `S2 × ICOND=4` stay refused fail-closed) |
| Dynamic depth (`DYNDEP=1`) + freq. shift (`ITFRE=1`) | `1` / `1` | **`gpu-validated`** | Nonstationary dynamic bathymetry (`SWSIP` frequency shift, non-XNL `M1-POS`; `ITFRE=0` stays `gpu-implemented`) |
| `PROP BSBT` (`PROPSC=1`) | `PROPSC=1` | **`gpu-validated`** | Stationary & nonstationary transport; stationary Cartesian & spherical full physics; Cartesian nonstationary full physics; `S2` obstacles & diffraction |
| `PROP SORDUP` (`PROPSC=2`) | `PROPSC=2` | **`gpu-validated`** | Stationary Cartesian & spherical transport/full physics (with SWAN's exact boundary/dry downgrades) and `S2` obstacles |
| `PROP S&L` (`PROPSC=3`) | `PROPSC=3` | **`gpu-validated`** | Cartesian nonstationary Stelling & Leendertse (`WAVAGE=0`, non-XNL `M1-POS`; spherical `PROPSC=3` and `WAVAGE>0` remain refused fail-closed) |
| Depth refraction (`IREFR=1`) | `1` | **`gpu-validated`** | Exact SWAN refraction (`SPROSD`) |
| `OFF SOURCES` (`OFFSRC=1`) | `0` / `1` | **`gpu-validated`** | Transport-only solves |

### Physics Source, Sink, Obstacle & Diffraction Terms

| SWAN Command / Switch | Value | Status | Implementation & Notes |
|---|---|---|---|
| `GEN3 WESTH` (`IWIND=5`, `IDRAG=1`) | `5` | **`gpu-validated`** | Yan / Westhuysen wind input (`SWIND5`), uniform or spatially varying (`VARWI`), exact `PRECOR` iteration-1 first-guess overrides |
| `WCAP` Westhuysen (`IWCAP=7`) | `7` | **`gpu-validated`** | Frozen-`P` Westhuysen whitecapping (`SWCAP`) |
| `QUAD` DIA (`IQUAD=2`) | `2` | **`gpu-validated`** | Consolidated Discrete Interaction Approximation (`SWSNL2`, Cartesian & spherical grids, `MSC >= 4`) |
| `QUAD` Exact WRT / XNL (`IQUAD=51,52,53`) | `51` / `52` / `53` | **`gpu-validated`** | Exact Webb–Resio–Tracy 4-wave interactions (`51` deep, `52` `DSCALE`, `53` finite-depth exact) via zero-global-scratch 2-Ring SMEM + whole-grid hoisting in `M1-POS` (Cartesian stationary `PRECOR` cold-start, `FULCIR != 0`, `LADDS=0`, strict Mode 1; `XNL × NSTATC!=0/ICOND=4/DYNDEP/PROPSC=3` refused fail-closed; dual-card native `sm_61` + `sm_120` `[M]` verified in `v2.2.0`) |
| `TRIAD` LTA (`ITRIAD=1`) | `1` | **`gpu-validated`** | Lumped Triad Approximation (`SWLTA`, Eldeberky biphase `IBIPH=1`) |
| `TRIAD` DCTA (`ITRIAD=5`) | `5` | **`gpu-validated`** | Collinear Decoupled Triad Approximation (`SWDCTA`, `TCOLL=T`, stored or on-the-fly `QTL2`) |
| `BREAKING CONSTANT` (`ISURF=1`) | `1` | **`gpu-validated`** | Battjes–Janssen (`FRABRE`/`SSURF`, constant `gamma`, `IFRSRF=0`, `IDISRF=0`, `EMAX` rescale, `PHILIM`) |
| `FRICTION JONSWAP` (`IBOT=1`) | `1` | **`gpu-validated`** | Uniform JONSWAP bottom friction (`SBOT`) |
| `FRICTION COLLINS` (`IBOT=2`) | `2` | **`gpu-validated`** | Collins bottom friction; promoted (`strict`, `sm_61`; `sm_120` sealed by the `v2.0.0` release slot) |
| `FRICTION MADSEN` (`IBOT=3`) | `3` | **`gpu-validated`** | Madsen bottom friction; promoted (`strict`, `sm_61`; `sm_120` sealed by the `v2.0.0` release slot) |
| Spatially variable friction (`VARFR=1`) | `1` | **`gpu-validated`** | `INPGRID FRICTION` + `FullPhysEngine::update_friction()` (sand vs volcanic reef); promoted (`strict`, `sm_61` and `sm_120`) |
| `OBSTACLE` (`NUMOBS>0`) | `>0` | **`gpu-validated`** | Regular stationary Cartesian `LADDS=0` obstacles (`PROPSC in {1,2}` `BSBT`/`SORDUP`) via `s2_release_scope`: constant (`TRTYPE=0`) & Goda (`TRTYPE=1`) transmission, specular/diffuse/frequency-dependent reflection, freeboard/quay (`KT/KR > 1` abandons fail-closed; `TRTYPE 2/11/12` refused fail-closed) |
| `DIFFRACTION` (`IDIFFR=1`) | `1` | **`gpu-validated`** | Holthuijsen (2003) diffraction via `s2_release_scope` (strictly stationary Cartesian `PROPSC=1` BSBT, `LADDS=0`, optional composition with `NUMOBS>0`) |
| Dissipation outputs (`LADDS=1`) | Exact fixture sets | **`gpu-validated`** | Registered term sets in `kLaddsFixtures` (`SBOT`, `SBOT+SURF+QUAD`, `WIND+WCAP`, `SURF+QUAD+LTA`, `SURF+QUAD+DCTA`, `SBOT+SURF+WIND+QUAD+DCTA` Cartesian, `SBOT+SURF+WIND+DCTA` spherical BSBT). Unlisted `LADDS=1` combinations fail closed to Fortran. |

---

## 3. `gpu-implemented` Features in `v2.3.0` (Validation Builds Only — Release Builds Fail Closed)

All `65` rows below are ported and bit-exact in validation builds (CPU & CUDA, admitted only with `SWG_ADMIT=implemented`). A release build runs any deck requesting them **seamlessly on SWAN 41.51's embedded Fortran solver** (`SWG_FALLBACK=cpu`) until the row is promoted to `gpu-validated` (row by row, after critic-passed oracle evidence):

| Feature Group | SWAN Switches | Evidence in `v2.3.0` | Status |
|---|---|---|---|
| **Curvilinear Grids & Ambient Currents** | `OPTG=3`, `ICUR=1`, `ITFRE=0`, `IREFR=0`, `BRESCL=0` | `0 / 83,046,352` bit diffs across 6 curvilinear/current decks | **`gpu-implemented`** |
| **Unstructured Triangular Meshes** | `OPTG=5` | Exact 1-ring RAW+WAR upwind DAG (`497/497` tests + `3/3` pinned capsules); live `OPTG=5` validation decks `0` diffs | **`gpu-implemented`** |
| **Extended Wind / Wcap / Breaking / Triads / ST6** | `IGEN=1,2,4`, `IWIND=1..4,8`, `IWCAP=1..5,8`, `IDRAG=2..6`, `ISURF=2,3,4,6,7`, `IFRSRF=1`, `IDISRF=1`, `IQUAD=1,3,4,8`, `ITRIAD=2,3,11`, `IBOT=4,5`, `IBIPH=0,2,3` | Subroutines verified bit-exact vs verbatim SWAN `.o` objects (`108/108` routines, `195/195` CUDA tests, `0` spills) | **`gpu-implemented`** |
| **Special Coastal & Polar Physics** | `IVEG=1..2`, `IMUD=1`, `IICE=1..6`, `ITURBV=1`, `IBRAG=1..4`, `IQCM=1..2`, `LSETUP=1..2`, `LSRFB=1`, `ONED=1`, `KREPTX=1` | Subroutines verified bit-exact vs verbatim SWAN `.o` objects (`65/65` routines, `146/146` CUDA `0`-ULP tests, `0` spills) | **`gpu-implemented`** |

---

## 4. Machine-Readable Verification

Inspect or verify consistency between `features.yaml` and `src/abi/gate.cpp` at any time:

```bash
python3 -I tests/m1a/check_features.py .
python3 -I tools/matrix_census.py --root . --check
```
