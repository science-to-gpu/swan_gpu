# Feature Coverage Matrix

SWAN_GPU maintains a **machine-verified feature matrix** linking [`features.yaml`](https://github.com/science-to-gpu/swan_gpu/blob/main/features.yaml), the runtime gate (`src/abi/gate.cpp`), and the exhaustive SWAN 41.51 source census ([`docs/FULL_RELEASE_MATRIX.md`](https://github.com/science-to-gpu/swan_gpu/blob/main/docs/FULL_RELEASE_MATRIX.md), covering `128` discrete numerical option values across `36` SWAN 41.51 switches).

!!! info "How Admission Works (Zero Silent Approximations)"
    A solve is admitted to the GPU **only** when:
    1. **Every reachable option row** evaluates to `gpu-validated` (release builds) or `gpu-implemented` (validation builds with `SWG_ADMIT=implemented`), **AND**
    2. **A slice predicate** (`transport_admissible`, `coastal_admissible`, `m1pos_admissible`, `unstruct_release_scope`, or `s2_release_scope`) approves the exact combination of options.

    Everything else stays **fail-closed**: it either runs SWAN 41.51's embedded Fortran solver (`SWG_FALLBACK=cpu`) or terminates with status `-4` (`SWG_FALLBACK=none`).

---

## 1. Release Status Overview (`v3.1.0`)

**`v3.1.0` option accounting — all `128` discrete values of the `36` SWAN 41.51 numerical switches, `0` gaps:** `59` gpu-validated + `62` gpu-implemented + `7` host-io = `128`.
- **`59` gpu-validated** (`46` explicit `features.yaml` rows + `11` gated-off defaults + `2` implied): run on the GPU in *release* builds, critic-reviewed, `0` bit differences vs serial SWAN 41.51 (`strict` FP: natively measured `[M]` on both `sm_61` and `sm_120` across all `59/59` values).
- **`62` gpu-implemented**: ported and bit-exact in validation, admitted on the GPU only by *validation* builds (`SWG_ADMIT=implemented`); release builds run these options on SWAN 41.51's embedded Fortran solver (fail-closed, never approximated).
- **`7` host-io** (`NSTATC=-1`, `ICOND=0..3`, `BNAUT=0/1`): handled by SWAN's own Fortran front end before/after the solve.
- `gpu-implemented` is **not** `gpu-validated`: never quote `128` as "GPU-validated".

!!! info "`v2.4.0` Native Dual-Architecture Evidence Scope (`sm_61` + `sm_120` `[M]`)"
    **All `59/59` `gpu-validated` values (`46/46` explicit `features.yaml` rows) are 100% natively measured `[M]` on BOTH GTX 1080 Ti (`sm_61`) AND RTX 5090 (`sm_120`, CUDA 13.1, commit `ea4f9f6`, receipts `b23a5191d0cf…` & `5bc43ef548d7…`).** The native post-flip `sm_120` release run verified **`29/29` promotion decks** (`4` `v2.4.0` KOMEN + `8` `v2.4.0` `OPTG=5` incl. TU Delft `f32harin` + `8` `v2.3.0` `M1-POS` + `9` `v2.3.0` `S2`), **`118/118` cross-host output files** 100% byte-exact vs attested serial (`013bcd2f…`) and pinned serial (`bbd80445…`), direct release `swg-serve` (`crc32=b41bc252`) & `batch_fp_tool` (`sha256=df85dded…`), **`15/15` `compute-sanitizer` (`0/0/0`)**, and **`4/4` native CUDA 13.1 DSOs** with `0` spills / `0 B` local memory / `0` PTX / `0` release mutants — closing the historical `v2.3.0` `sm_120` `[I]/[U]` caveat. See [Release Policy §3](release-policy.md#3-mandatory-validation-gates-before-any-tag).

| Status Class | Count (Census of 128 Values) | Meaning |
|---|---:|---|
| **`gpu-validated` (`strict`: `sm_61` `[M]` + `sm_120` `[M]`, all `59/59`)** | **59** (`46` explicit `features.yaml` rows + `11` gate-off + `2` implied) | Critic-reviewed, bit-exact (`0` bit diffs vs serial SWAN 41.51), natively measured `[M]` on both `sm_61` and `sm_120`, admitted in release `swangpu` & `swg-serve`. |
| **`gpu-implemented`** | **62** | Ported and bit-exact in validation (CPU & CUDA); admitted only by validation builds (`SWG_ADMIT=implemented`); release builds run them on the embedded Fortran solver. |
| **`host-io`** | **7** (`NSTATC=-1`, `ICOND=0..3`, `BNAUT=0/1`) | Handled natively by SWAN 41.51's Fortran front end before/after solve dispatch. |
| **`release-1-gap` / `release-2-full`** | **0 / 0** | No unaccounted value remains (`docs/FULL_RELEASE_MATRIX.json`). |

The detailed per-option tables below list the validated rows; the `features.yaml` file is the authority for every row (`108` rows = `46` gpu-validated + `62` gpu-implemented).

---

## 2. Validated GPU Features in `v3.1.0` (`strict` FP, `sm_61` + `sm_120`)

### Grids & Coordinate Systems

| SWAN Option | Value | Status | Slice / Notes |
|---|---|---|---|
| `CGRID REGULAR` (`OPTG=1`) | `regular` | **`gpu-validated`** | 2-D structured regular grids (including non-zero rotation `alpc` in hosted M1-POS runs; `alpc=0` required in `FullPhysEngine` inverse ABI and `s2_release_scope`) |
| `CGRID UNSTRUCTURED` (`OPTG=5`) | `unstructured` | **`gpu-validated`** | Unstructured triangular meshes (`stage2-unstruct-exec`, exact 1-ring RAW+WAR upwind DAG, promoted in `v2.4.0`) strictly within `unstruct_release_scope` (`FULCIR=1`, `IREFR=1`, `ITFRE=1`, `BRESCL=1`, `ACUPDA=1`, `IGEN=3`, `IDRAG=1`, `VARFR=0`, `VARWI=0`, `VARWLV=0`, `ALPC=0`, no `AGROW`, `WAVAGE=0`, `PNUMS(21)=1`, `LADDS=0`, `DYNDEP=0`, `ICUR=0`); out-of-scope `OPTG=5` combinations fail closed (`gpu-implemented` / embedded Fortran fallback). |
| `COORD CARTESIAN` (`KSPHER=0`) | `0` | **`gpu-validated`** | Cartesian meters (`m1a-transport`, `m1b-coastal-core`, `m1b-m1pos-integrate`, `stage2-unstruct-exec`, `stage2-s2-structured`) |
| `COORD SPHERICAL` (`KSPHER=1`) | `1` | **`gpu-validated`** | Stationary spherical `CCM` with `COSLAT`/`DSPHER` (`BSBT` & `SORDUP`, `IQUAD=0` or `IQUAD=2` DIA, and in-scope `OPTG=5`; spherical `IQUAD=51/52/53` XNL, `PROPSC=3` S&L, nonstationary / `DYNDEP`, and spherical `S2` obstacles/diffraction remain refused fail-closed) |
| `MODE TWODIMENSIONAL` (`ONED=0`) | `0` | **`gpu-validated`** | Full 2-D computational grids |
| Non-repeating X (`KREPTX=0`) | `0` | **`gpu-validated`** | Standard open/coastal domain |

### Modes, Initialization, Dynamic Depth & Propagation Schemes

| SWAN Option | Value | Status | Notes |
|---|---|---|---|
| `MODE STATIONARY` (`NSTATC=0`) | `0` | **`gpu-validated`** | Full physics (`M1-POS`), coastal, transport, unstructured (`OPTG=5`), and `S2` obstacle/diffraction slices |
| `MODE NONSTATIONARY` (`NSTATC=1`) | `1` | **`gpu-validated`** | Pure transport (`BSBT`, device `SNEXTI` handoff), Cartesian nonstationary full physics (`PROPSC=1` BSBT & `PROPSC=3` S&L, non-XNL), and in-scope nonstationary `OPTG=5` are `gpu-validated` in `v3.1.0`; nonstationary `IQUAD=51/52/53` XNL and nonstationary `S2` remain `gpu-implemented` (§3) |
| `INIT HOTSTART` (`ICOND=4`) | `4` | **`gpu-validated`** | Stationary & nonstationary hotstart continuation (non-XNL `M1-POS`; `IQUAD=51/52/53 × ICOND=4`, `OPTG=5 × ICOND=4`, and `S2 × ICOND=4` stay refused fail-closed) |
| Dynamic depth (`DYNDEP=1`) + freq. shift (`ITFRE=1`) | `1` / `1` | **`gpu-validated`** | Nonstationary dynamic bathymetry (`SWSIP` frequency shift, non-XNL `M1-POS`; `ITFRE=0` stays `gpu-implemented`) |
| `PROP BSBT` (`PROPSC=1`) | `PROPSC=1` | **`gpu-validated`** | Stationary & nonstationary transport; stationary Cartesian & spherical full physics; Cartesian nonstationary full physics; `S2` obstacles & diffraction |
| `PROP SORDUP` (`PROPSC=2`) | `PROPSC=2` | **`gpu-validated`** | Stationary Cartesian & spherical transport/full physics (with SWAN's exact boundary/dry downgrades) and `S2` obstacles |
| `PROP S&L` (`PROPSC=3`) | `PROPSC=3` | **`gpu-validated`** | Cartesian nonstationary Stelling & Leendertse (`WAVAGE=0`, non-XNL `M1-POS`; spherical `PROPSC=3` and `WAVAGE>0` remain refused fail-closed) |
| Depth refraction (`IREFR=1`) | `1` | **`gpu-validated`** | Exact SWAN refraction (`SPROSD`) |
| `OFF SOURCES` (`OFFSRC=1`) | `0` / `1` | **`gpu-validated`** | Transport-only solves |

### Physics Source, Sink, Obstacle & Diffraction Terms

| SWAN Command / Switch | Value | Status | Implementation & Notes |
|---|---|---|---|
| `GEN3 KOMEN` (`IWIND=3`, `IDRAG=1`) | `3` | **`gpu-validated`** | Snyder / Komen wind input (`SWIND3`, `DRAG WU`, non-`AGROW`, `IQUAD=2` DIA, `LADDS=0`, promoted in `v2.4.0` across `M1-POS`, `swg-serve`, `FullPhysEngine`, and in-scope `OPTG=5`; `GEN3 KOMEN` without `WIND` `IWIND=0+IWCAP=1`, `DRAG FIT`, `AGROW`, `IQUAD=0` in `M1-POS`, `LADDS=1`, and `XNL × KOMEN` fail closed) |
| `GEN3 WESTH` (`IWIND=5`, `IDRAG=1`) | `5` | **`gpu-validated`** | Yan / Westhuysen wind input (`SWIND5`), uniform or spatially varying (`VARWI`), exact `PRECOR` iteration-1 first-guess overrides |
| `WCAP` Komen (`IWCAP=1`) | `1` | **`gpu-validated`** | Komen (1984) whitecapping (`SWCAP`, paired with `IWIND=3` in `M1-POS` and in-scope `OPTG=5`, promoted in `v2.4.0`) |
| `WCAP` Westhuysen (`IWCAP=7`) | `7` | **`gpu-validated`** | Frozen-`P` Westhuysen whitecapping (`SWCAP`) |
| `QUAD` DIA (`IQUAD=2`) | `2` | **`gpu-validated`** | Consolidated Discrete Interaction Approximation (`SWSNL2`, Cartesian, spherical, and in-scope `OPTG=5` grids, `MSC >= 4`) |
| `QUAD` Exact WRT / XNL (`IQUAD=51,52,53`) | `51` / `52` / `53` | **`gpu-validated`** | Exact Webb–Resio–Tracy 4-wave interactions (`51` deep, `52` `DSCALE`, `53` finite-depth exact) via zero-global-scratch 2-Ring SMEM + whole-grid hoisting in `M1-POS` (Cartesian stationary `PRECOR` cold-start, `FULCIR != 0`, `LADDS=0`, `GEN3 WESTH`, strict Mode 1; `XNL × NSTATC!=0/ICOND=4/DYNDEP/PROPSC=3/KOMEN` refused fail-closed; dual-card native `sm_61` + `sm_120` `[M]` verified) |
| `TRIAD` LTA (`ITRIAD=1`) | `1` | **`gpu-validated`** | Lumped Triad Approximation (`SWLTA`, Eldeberky biphase `IBIPH=1`) |
| `TRIAD` DCTA (`ITRIAD=5`) | `5` | **`gpu-validated`** | Collinear Decoupled Triad Approximation (`SWDCTA`, `TCOLL=T`, stored or on-the-fly `QTL2`) |
| `BREAKING CONSTANT` (`ISURF=1`) | `1` | **`gpu-validated`** | Battjes–Janssen (`FRABRE`/`SSURF`, constant `gamma`, `IFRSRF=0`, `IDISRF=0`, `EMAX` rescale, `PHILIM`) |
| `FRICTION JONSWAP` (`IBOT=1`) | `1` | **`gpu-validated`** | Uniform JONSWAP bottom friction (`SBOT`) |
| `FRICTION COLLINS` (`IBOT=2`) | `2` | **`gpu-validated`** | Collins bottom friction; promoted (`strict`, `sm_61` and `sm_120`) |
| `FRICTION MADSEN` (`IBOT=3`) | `3` | **`gpu-validated`** | Madsen bottom friction; promoted (`strict`, `sm_61` and `sm_120`) |
| Spatially variable friction (`VARFR=1`) | `1` | **`gpu-validated`** | `INPGRID FRICTION` + `FullPhysEngine::update_friction()` (sand vs volcanic reef); promoted (`strict`, `sm_61` and `sm_120`) |
| `OBSTACLE` (`NUMOBS>0`) | `>0` | **`gpu-validated`** | Regular stationary Cartesian `LADDS=0` obstacles (`PROPSC in {1,2}` `BSBT`/`SORDUP`) via `s2_release_scope`: constant (`TRTYPE=0`) & Goda (`TRTYPE=1`) transmission, specular/diffuse/frequency-dependent reflection, freeboard/quay (`KT/KR > 1` abandons fail-closed; `TRTYPE 2/11/12` refused fail-closed) |
| `DIFFRACTION` (`IDIFFR=1`) | `1` | **`gpu-validated`** | Holthuijsen (2003) diffraction via `s2_release_scope` (strictly stationary Cartesian `PROPSC=1` BSBT, `LADDS=0`, optional composition with `NUMOBS>0`) |
| Dissipation outputs (`LADDS=1`) | Exact fixture sets | **`gpu-validated`** | Registered term sets in `kLaddsFixtures` (`SBOT`, `SBOT+SURF+QUAD`, `WIND+WCAP`, `SURF+QUAD+LTA`, `SURF+QUAD+DCTA`, `SBOT+SURF+WIND+QUAD+DCTA` Cartesian, `SBOT+SURF+WIND+DCTA` spherical BSBT). Unlisted `LADDS=1` combinations fail closed to Fortran. |

---

## 3. `gpu-implemented` Features in `v3.1.0` (Validation Builds Only — Release Builds Fail Closed)

All `62` rows below are ported and bit-exact in validation builds (CPU & CUDA, admitted only with `SWG_ADMIT=implemented`). A release build runs any deck requesting them **seamlessly on SWAN 41.51's embedded Fortran solver** (`SWG_FALLBACK=cpu`) until the row is promoted to `gpu-validated` (row by row, after critic-passed oracle evidence):

| Feature Group | SWAN Switches | Evidence in `v3.1.0` | Status |
|---|---|---|---|
| **Curvilinear Grids & Ambient Currents** | `OPTG=3`, `ICUR=1`, `ITFRE=0`, `IREFR=0`, `BRESCL=0` | `0 / 83,046,352` bit diffs across 6 curvilinear/current decks | **`gpu-implemented`** |
| **Extended Wind / Wcap / Breaking / Triads / ST6** | `IGEN=1,2,4`, `IWIND=1,2,4,8`, `IWCAP=2..5,8`, `IDRAG=2..6`, `ISURF=2,3,4,6,7`, `IFRSRF=1`, `IDISRF=1`, `IQUAD=1,3,4,8`, `ITRIAD=2,3,11`, `IBOT=4,5`, `IBIPH=0,2,3` | Subroutines verified bit-exact vs verbatim SWAN `.o` objects (`108/108` routines, `195/195` CUDA tests, `0` spills) | **`gpu-implemented`** |
| **Special Coastal & Polar Physics** | `IVEG=1..2`, `IMUD=1`, `IICE=1..6`, `ITURBV=1`, `IBRAG=1..4`, `IQCM=1..2`, `LSETUP=1..2`, `LSRFB=1`, `ONED=1`, `KREPTX=1` | Subroutines verified bit-exact vs verbatim SWAN `.o` objects (`65/65` routines, `146/146` CUDA `0`-ULP tests, `0` spills) | **`gpu-implemented`** |

---

## 4. Machine-Readable Verification

Inspect or verify consistency between `features.yaml` and `src/abi/gate.cpp` at any time:

```bash
python3 -I tests/m1a/check_features.py .
python3 -I tools/matrix_census.py --root . --check
```

---

## 5. Differentiable SWAN v1 Scope (`libswg_adjoint.so`, `v3.1.0`)

`v3.1.0` keeps the forward SWAN 41.51 option census unchanged (`59` gpu-validated + `62` gpu-implemented + `7` host-io = `128`, `0` forward cubin diffs) and upgrades the reverse-mode adjoint library `libswg_adjoint.so` built by default in Release FP32 as a separate library (`SWG_BUILD_ADJOINT=ON`, `SWG_ADJ_ABI_VERSION=1`).

- **Verified on both `sm_61` and `sm_120` `[M]`:** Stationary regular Cartesian `M1-POS` capsules (`mode="discrete"` for `IQUAD=0` or no-wind `IQUAD=2`; `mode="dia_implicit"` with `v3.1.0` selective shift `r=0.50` for wind + `IQUAD=2` DIA), **`DCTA` (`ITRIAD=5`) AND `LTA` (`ITRIAD=1`, incl. `B>1, G=1`)**, all `7` parameters (`depth`, `wlev`, `cf` + `VARFR`, `psurf`, uniform `wind` AND **spatial `VARWI` wind `[B, 2, N]`**, `bc_spec`, `initial_ac2` `ICOND=4`), `10` differentiable observables (`HS`, `HS2`, `TM01`, `DIR`, `DSPR`, `QB`, `DISSURF`, `UBOT`, `URMS`, `AC2`), `full_tape`/`revolve`/`host_spill` checkpointing, rotated/nautical/energy conventions, `4/4` matched-$K$ `thresh_r` oracles (`0/48,384` diffs, `L2 <= 1.22e-7`), `9/9` `VARWI`/`LTA` + `ITRIAD=0` negative control (`max VJP L2 = 1.811e-7`), **`B4` (`43 PASS / 63 UNSCORED / 0 FAIL`, max `1.613%`)**, `6/6` persistent-engine reuse/mutation checks, `20` repeated/permuted GPU backwards (`0` bit diffs), and `6/6` `compute-sanitizer` `0` errors/warnings/hazards (plus `s1_thresh_shift` CPU FP64 duality `G2 <= 1.96e-15`/`2.17e-15` and `130+130 UBSan+12` CPU `pybridge` contract suite PASS on both hosts).
- **Card/host-scoped proofs & `[U]` gaps:** `44/44` FP64 derivative anchors (`352` pairs) verified on **CPU FP64 (dev host)**; synthetic-twin `G5-lite` (`6/6` starts, re-verified with `r=0.50`) verified on **`sm_61`** (`sm_120` `[U]`).
- **Experimental:** `haringvliet01` in `dia_implicit` mode (`sm_61` `6.07–6.27×` C/Py, `s2` `6.10–6.37×`, `6/6` G6 PASS; `sm_120` `5.93–6.29×` C / `5.92–6.28×` Py, `s2` `6.35–6.76×` `< 8.0×` ADR-0009 bar, `5/6` under tightened `6.5×/1.05×` bar -> `g6_capi_sm120.json` `passed: false` on `B=8` `s2=6.76×` / C untaped `1.140×`, plus irreducible `PHILIM` kink-band non-smoothness under zero forward edits).
- **Fail-closed refused / unverified:** `mode="ift"`, Exact 4-Wave `IQUAD=51–53`, `prod` FP builds, nonstationary/unstructured/curvilinear/S2 decks, and argmax observables (`RTP`/`PDIR`/`TPS`) fail closed; `torch_op` / `jax_op` carry `FRAMEWORK_VERIFIED = False`. See [Differentiable SWAN](differentiable-swan.md).
