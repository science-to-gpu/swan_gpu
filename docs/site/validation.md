# Community Validation Suite

Every figure and table on this page is a **live measured `[M]` verification** comparing **pristine serial SWAN 41.51** (`gfortran -O`, tarball SHA-256 `325c229f...`, serial oracle pin `bbd80445...` and cross-host attested `013bcd2f...`) against the **shipped release CUDA `host/swangpu` binary** (`SWG_BACKEND=cuda SWG_FALLBACK=none`, `SWG_ADMIT` unset — strictly limited to the `46` formally `gpu-validated` rows in `features.yaml` as of `v2.4.0`–`v3.1.0`; the 14-deck coastal testbank snapshot below was captured on the `34` rows of `v2.0.0`, §2b verifies the `3` `v2.2.0` `IQUAD=51/52/53` rows natively on both `sm_61` & `sm_120`, §2c covers the `6` `v2.3.0` rows + spherical `DIA`/`SORDUP`, §2d verifies the `3` newly promoted `v2.4.0` rows (`OPTG=5` + `GEN3 KOMEN`) AND the full `29/29`-deck native RTX 5090 `sm_120` release proof upgrading all `59/59` `gpu-validated` values to native `[M]` on both cards, and [Differentiable SWAN](differentiable-swan.md) documents the `v3.1.0` `libswg_adjoint.so` card/host-scoped qualification: `G1`/`G2`/`thresh_r`/`VARWI`+`LTA`/`B4`/conventions/reuse/sanitizers/`G6` on both `sm_61` and `sm_120`, CPU FP64 `s1_thresh_shift` & CPU `pybridge` on both hosts, `G3a` `44/44` anchors on CPU FP64 (dev host), and re-verified synthetic-twin `G5-lite` on `sm_61` [`sm_120` `[U]`]).

!!! info "Independent Validation Against Official TU Delft SWAN 41.51"
    All reference outputs are produced directly by **SWAN 41.51** (*Copyright © 1993–2024 Delft University of Technology*, licensed under `GPL-3.0-or-later`). SWAN_GPU is an independent community GPU port and is not affiliated with or endorsed by TU Delft or the official SWAN team.

---

## 1. Real 2D Coastal Wavefields (Native Full-Resolution Parity)

Comparing full-resolution 2D spatial grids cell-by-cell against serial SWAN 41.51 confirms **zero IEEE-754 float32 bit differences (`max |ΔHsig| = 0.000000 m`)** across both the classic **TU Delft Haringvliet Estuary** benchmark (`f31har01`, `99×89` Cartesian, full DIA + triads + breaking + friction + wind) and the **Atlantic Nearshore Island Shelf** operational nesting grid (`315×246` spherical, `BOUNDNEST1` + full coastal physics):

![Real 2D Coastal Wavefields: Serial SWAN 41.51 vs Release CUDA SWAN_GPU](assets/charts/community_2d_wavefields.svg)

| 2D Spatial Domain | Native Grid | Valid Wet / Dry Cells | Bathymetry Range | Peak `Hsig` | `max \|ΔHsig\|` | Bit Diffs (`Hsig`) | `.mat` SHA-256 (Serial == GPU) |
|---|---|---:|---:|---:|---:|---:|---|
| **Haringvliet Estuary (`haringvliet01`)** | `99×89` Cart (`km`) | `4,999` / `3,812` | `-4.5 – 27.0 m` | `3.270 m` | **`0.000000 m`** | **`0 / 8,811`** | `b1b477b12b00...` |
| **Atlantic Nearshore Nest (`canairy_nest`)** | `315×246` Sph (`°E/°N`) | `49,235` / `28,255` | `0.06 – 2,217.2 m` | `3.450 m` | **`0.000000 m`** | **`0 / 77,490`** | `0b76d8419213...` |
| **Coastal Surf Breaking (`m3_ladds_dissurf`, JONSWAP)** | `25×17` Cart (`km`) | `409` / `16` | `1.4 – 12.7 m` | `2.202 m` | **`0.000000 m`** (`0.0 m²/s` `DISSURF`) | **`0 / 425`** | `9c89032fecf6...` |

<sub>Note: `DISSURF` (`Ssurf`) physical units follow SWAN 41.51 `swanmain.ftn:2567` (`m²/s`, max `0.000801 m²/s` on `m3_ladds_dissurf` JONSWAP; the Collins and Madsen `VARFR` variants also achieved `0 / 425` bit differences).</sub>

---

## 2. 14-Deck Community Testbank & Coastal Parity Scorecard

Across **14 unmodified release-admitted SWAN 41.51 decks** (`15` authoritative release CUDA dispatches, including both steps of non-stationary `m1a_nonstat2`) spanning the TU Delft testbank, non-stationary transport, spherical grids, nonlinear quadruplet/triad interactions (`DIA`, `DCTA`, `LTA`), wind growth & whitecapping (`GEN3 WESTH`), spatially variable Collins & Madsen bottom friction (`IBOT=2/3`, `VARFR=1`), depth-induced surf breaking (`QB`, `DISSURF`, `DISBOT`), and parent→nest island grids, shipped release CUDA `swangpu` matched serial SWAN 41.51 across **`52 / 52` byte-identical output files**, **`144,417,640` float32 words** (`142,460,890` structured `AC2` spectral hotfile floats per `swanpre1.ftn:6898–6939` + `1,956,750` MAT-5 floats), and **`1,366` parsed table values** with **`0` bit differences**:

![Community Validation Scorecard: 14 Real SWAN 41.51 Decks](assets/charts/community_testbank_parity.svg)

| Deck | Category | Serial `swan.exe` | Release `swangpu` (`sm_61`) | Files Exact | `AC2` Float32 | `MAT` Float32 | Table Vals | Bit Diffs |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`haringvliet01`** | TU Delft Testbank | `21.687 s` | **`1.369 s`** | `6/6` | `5,948,928` | `52,866` | `120` | **`0`** |
| **`refrac`** | TU Delft Testbank | `1.956 s` | **`0.385 s`** | `4/4` | `10,874,266` | `0` | `671` | **`0`** |
| **`m1a_nonstat2`** (`2` steps) | Propagation & Grids | `5.078 s` | **`0.456 s`** | `7/7` | `5,948,928` | `52,866` | `184` | **`0`** |
| **`m3_ibot2_sph_varfr`** | Propagation & Grids | `0.453 s` | **`0.494 s`** | `4/4` | `749,952` | `7,161` | `60` | **`0`** |
| **`m1b_nl_triad`** (`DCTA`) | Coastal Physics | `4.881 s` | **`1.635 s`** | `4/4` | `1,821,312` | `17,391` | `60` | **`0`** |
| **`m1b_nl_triad_lta`** (`LTA`) | Coastal Physics | `4.450 s` | **`2.115 s`** | `4/4` | `1,821,312` | `17,391` | `60` | **`0`** |
| **`m1b_wind_cap`** | Coastal Physics | `3.112 s` | **`1.562 s`** | `4/4` | `1,464,192` | `15,252` | `65` | **`0`** |
| **`m1b_sbot`** | Coastal Physics | `0.796 s` | **`0.467 s`** | `4/4` | `1,464,192` | `12,710` | `55` | **`0`** |
| **`m1b_surf`** | Coastal Physics | `6.199 s` | **`1.541 s`** | `4/4` | `2,178,432` | `24,583` | `91` | **`0`** |
| **`m3_ladds_jonswap`** | Variable Friction & Surf | `0.600 s` | **`0.538 s`** | `2/2` | `474,300` | `3,825` | `0` | **`0`** |
| **`m3_ladds_collins`** | Variable Friction & Surf | `0.499 s` | **`0.500 s`** | `2/2` | `474,300` | `3,825` | `0` | **`0`** |
| **`m3_ladds_madsen`** | Variable Friction & Surf | `0.248 s` | **`0.339 s`** | `2/2` | `474,300` | `3,825` | `0` | **`0`** |
| **`canairy_parent`** | Operational Nesting | `29.428 s` | **`2.313 s`** | `3/3` | `53,545,680` | `737,685` | `0` | **`0`** |
| **`canairy_nest`** | Operational Nesting | `31.934 s` | **`2.506 s`** | `2/2` | `55,220,796` | `1,007,370` | `0` | **`0`** |
| **Total (14 Decks, 15 Dispatches)** | **All Categories** | **`111.321 s`** | **`16.220 s`** | **`52/52`** | **`142,460,890`** | **`1,956,750`** | **`1,366`** | **`0`** |

<sub>Note: Single-process `swangpu` wall times above are fidelity-run observations that include full process startup, Fortran input/output, and CUDA context initialization (they are not paired idle-GPU timing benchmarks). For formally timed kernel, persistent `swg-serve`, and batched inverse benchmarks, see [Benchmarks & Fidelity](benchmarks.md).</sub>

---

## 2b. Exact 4-Wave Physics (`S_nl4` / WRT / XNL, `IQUAD=51/52/53`) Verification & Conservation {#exact-4wave-validation}

In `v2.2.0`, exact Webb–Resio–Tracy four-wave physics (`IQUAD=51` deep, `IQUAD=52` depth-scaled `DSCALE`, `IQUAD=53` finite-depth exact) cleared the full strict validation ladder against pristine serial SWAN 41.51 (`bbd80445`, [`docs/site/data/xnl_crown.json`](data/xnl_crown.json)):

![SWAN_GPU Exact 4-Wave Validation & Conservation Scorecard](assets/charts/xnl_4wave_validation.svg)

- **Pristine Serial SWAN 41.51 Fortran Oracle Parity (`sm_61` & `sm_120` `[M]`):** **`0` IEEE-754 bit differences** against pristine serial SWAN 41.51 (`bbd80445` on `sm_61` and attested `013bcd2f` on `sm_120`, `56/56` cross-host byte-identical) across `14/14` hosted crown decks (`56/56` SHA-256 files on both cards), `10/10` S2 + `4/4` M1-POS decks (`16/16` batched `G=B` oracle slots, `B=8` `ICOND=4`, `505,656` AC2 bins), `3/3` promoted release-strict `IQUAD=51/52/53` decks, **`11,880` direct verbatim Fortran `XNL_MAIN` `.o` words** (`3 × (1,080 + 1,080 + 1,800)` for `IQUAD=51/52/53` across 3 GPU kernels on both cards), and `72/72` Haringvliet DIA control sweeps (`+0.07%` on `sm_61`, `+0.40%` on `sm_120`).
- **CUDA-vs-CPU-2Ring & CUDA-Arm Internal Parity (`sm_61` & `sm_120` `[M]`):** **`0` bit differences** across **`66,240` standalone CUDA-vs-CPU-2Ring regression words** (`78,120` total standalone words = `11,880` Fortran `.o` + `66,240` CUDA-vs-CPU on both cards), `522,900` whole-grid hoist shadow bins (`791` hoisted pts), `189,216` 3-seed CPU permutation bins (`101, 202, 303`), **`11,161,116` real 2D `100×100` E2E CUDA-arm bins** (`hoist-m1pos` & `hoist-s2` vs `legacy-s2`, `0` loop allocs on both cards), and `88,016 B` (`86 KiB`, `msc=56, mdc=108`) native `sm_120` opt-in SMEM single+multi-thread launches (`0` diffs vs CPU reference).
- **Independent FP64 Conservation, Mutants & Sanitizers (`[M]`):** Pre-tail deep action conservation residual `r_N = 5.61×10⁻⁸` (`< 10⁻⁶`), independent FP64 `Q_CHKCONS` cross-checks `3.15×10⁻⁶` (`IQUAD=51`), `5.52×10⁻⁶` (`IQUAD=52`), and `2.47×10⁻⁶` (`IQUAD=53`) against pristine Fortran (`< 10⁻⁴` gate), exact `|I_GPU − I_Fortran| = 0.0` bit identity across `(N, E, Px, Py)`, **`21/21` strict mutants killed**, and **`0/0/0`** `compute-sanitizer` (`memcheck`/`racecheck`/`synccheck`) errors on both `sm_61` and `sm_120`.
- **Fail-Closed Release Refusals (`sm_61` & `sm_120` `[M]`):** Release `swangpu` admits Cartesian stationary `PRECOR` full-circle `LADDS=0` `GEN3 WESTH` `IQUAD=51/52/53` decks without `SWG_ADMIT` (`3/3` bit-exact verified natively on both `sm_61` and `sm_120`), while S2-only `IQUAD=51–53` combinations (`ICUR=1`, `ICOND=4`, `NSTATC=1`, `DYNDEP=1`, `PROPSC=3`, `GEN3 KOMEN`, `1D`, `LADDS=1`, `LPREDT` cold-start, spherical `KSPHER=1`), `xnl4v5.cfg`, `SWG_XNL_MODE=fast` / `SWG_XNL_LAG`, and `prod` DSOs fail closed with exact diagnostic reasons (`4/4` native `sm_120` + `11/11` `sm_61` negative proofs).

---

## 2c. `v2.3.0` Promotions: Nonstationary Full Physics, Spherical `DIA`/`SORDUP`, Obstacles & Diffraction {#v23-promotions-validation}

In `v2.3.0`, `6` additional explicit rows (`init.icond=4`, `depth.dyndep=1`, `propagation.itfre=1`, `propagation.scheme=PROPSC=3`, `obstacles.numobs=>0`, `diffraction.idiffr=1`) plus spherical `DIA` (`KSPHER>0 × IQUAD=2`) and spherical `SORDUP` (`KSPHER>0 × PROPSC=2`) cleared strict bit-exact release verification against pinned serial SWAN 41.51 (`bbd80445`) on `sm_61` `[M]`:

- **Nonstationary Full Physics (`SP-B`) & Spherical `DIA`/`SORDUP` (`M1-POS`, `scripts/gate_v23_m1pos_promo.sh --mode release`):** Verified **`0` IEEE-754 bit differences** on release `swangpu` (CPU & CUDA `sm_61`) across Cartesian nonstationary full physics (`NSTATC=1` `BSBT`/`S&L`), stationary & nonstationary `ICOND=4`, `DYNDEP=1 + ITFRE=1` (`SWSIP`), and stationary spherical `DIA`/`SORDUP`, and on direct `swg-serve` and `FullPhysEngine` across stationary spherical `DIA`/`SORDUP` and stationary `ICOND=4` warm-starts, alongside fail-closed refusals for `IQUAD=51/52/53 × NSTATC=1|ICOND=4|DYNDEP=1|PROPSC=3`, `KSPHER>0 × IQUAD=51/52/53`, `KSPHER>0 × PROPSC=3`, `KSPHER>0 × NSTATC=1|DYNDEP=1`, `swg-serve` nonstationary capsules & `load_p4 × ICOND=4`, `PNUMS(30)!=0`, unfixtured `LADDS=1`, `FullPhysEngine` nonstationary base decks, `prod`, and unsealed architectures (`0` spills, `0` PTX on `sm_61` and offline `sm_120` `[M]`).
- **Obstacles & Diffraction (`S2` Release Scope, `scripts/gate_v23_s2_obs_diffr.sh --mode release`):** Independently asserts both `obstacles.numobs=>0` and `diffraction.idiffr=1` are `gpu-validated`, and executes all pinned stationary Cartesian obstacle-only (`PROPSC in {1,2}` `BSBT`/`SORDUP`, `TRTYPE=0/1`, reflection, freeboard/quay), diffraction-only (`IDIFFR=1`, strictly `BSBT`), and combined obstacle+diffraction decks on strict release `swangpu` (`SWG_FALLBACK=none`, CPU & CUDA `sm_61`) with **`0` bit differences** vs pinned serial `bbd80445` across `.hot`/`.mat`/`.tab`/`.spc`/`PRINT`, positive branch counters (`obst_cross > 0`, `diffrac_passes > 0`), fail-closed `KT/KR > 1` abandonment (`advance_status=-4`, `obst_msgerr>0`, `0` partial outputs; byte-identical Fortran fallback under `SWG_FALLBACK=cpu`), and full negative coverage across fresh/warm sessions, non-feature S2, spherical S2, nonstationary S2, `LADDS=1` S2, `prod`, and unsealed architectures.
- **Architecture Evidence Upgrade (`v2.3.0` → `v2.4.0`):** When `v2.3.0` shipped, strict `sm_61` parity was measured `[M]`, `sm_120` cubins were compiled and inspected offline `[M]`, and `sm_120` parity for those 6 rows was inferred `[I]` / native unmeasured `[U]`. **In `v2.4.0`, all `8` `v2.3.0` `M1-POS` decks and all `9` `v2.3.0` `S2` decks ran natively on RTX 5090 (`sm_120`, commit `ea4f9f6`, receipt `b23a5191d0cf…`) with `0` bit differences and `0/0/0` sanitizers, upgrading every `v2.3.0` row to native `[M]` on BOTH `sm_61` and `sm_120` (§2d below).**

---

## 2d. `v2.4.0` Promotions (`OPTG=5` Unstructured + `GEN3 KOMEN`) & Full Native `sm_120` Proof {#v24-promotions-validation}

In `v2.4.0`, `3` additional explicit rows (`grid.type=unstructured` `OPTG=5`, `wind.iwind=3` `GEN3 KOMEN`, `whitecapping.iwcap=1` `WCAP KOMEN`) cleared strict bit-exact release verification (`59` gpu-validated [`46` explicit rows] + `62` gpu-implemented + `7` host-io = `128`, `0` gaps), and **all `59/59` `gpu-validated` values (`46/46` explicit rows) are now 100% natively measured `[M]` on BOTH GTX 1080 Ti (`sm_61`) AND RTX 5090 (`sm_120`, CUDA 13.1, commit `ea4f9f6`)**:

- **`M1-POS GEN3 KOMEN` (`IWIND=3, IWCAP=1, IDRAG=1 Wu`, `scripts/gate_v24_komen_promo.sh --mode release`):** Verified **`0` IEEE-754 bit differences** on release `host/swangpu` (CPU & CUDA `sm_61` + native `sm_120`) across `4` KOMEN decks (`m3_komen_cart_fullphys`, `m3_komen_nstat_bsbt`, `m3_komen_nstat_sl`, `m3_komen_sph_sordup`) plus `haringvliet01` (`GEN3 KOMEN DRAG WU`), direct release `swg-serve` (`crc32=b41bc252`) and `FullPhysEngine` / `batch_fp_tool` (`sha256=df85dded…`), `3`-seed permutation checks (`101/202/303`), `6/6` mutants killed, `0%` `WESTH` SASS instruction regression, and `7/7` fail-closed negative decks (`DRAG FIT`, `AGROW`, `XNL`, `IQUAD=0` in `M1-POS`, `IWIND=3 + WCAP AB`, `IWIND=3 + OFF WCAP`, `LADDS=1`, with `prod` DSOs checked separately; `IWIND=0 + IWCAP=1`, i.e., `GEN3 KOMEN` without `WIND`, is refused by the same symmetric predicate in `m1pos_case.cpp:256` / `unstruct_case.cpp:837`, with no dedicated deck).
- **`OPTG=5` Unstructured Meshes (`stage2-unstruct-exec`, `scripts/gate_v24_unstruct_promo.sh --mode release`):** Verified **`0` IEEE-754 bit differences** on release `host/swangpu` (CPU & CUDA `sm_61` + native `sm_120`) across `8/8` `OPTG=5` decks including the official TU Delft Haringvliet unstructured mesh **`f32harin`** (`5,961` vertices / `5,798` active, `11,489` triangular cells), `v24_f32harin_komen`, spherical `v24_uns_sph_westh`, swell `v24_uns_swell_westh`, and nonstationary `v24_uns_nstat_fullphys`, alongside `8/8` mutants killed, `151` poison probes, and `46/46` fail-closed out-of-scope refusals (`WAVAGE>0` GSE, `VARFR`, `VARWI`, `LADDS=1`, `DYNDEP=1`, `ICUR=1`, `prod`).
- **Native RTX 5090 (`sm_120`, CUDA 13.1) Full Post-Flip Release Proof (`ea4f9f6`, receipts `b23a5191d0cf…` & `5bc43ef548d7…` `[M]`):**
  - **`29/29` release promotion decks** (`4` `v2.4.0` KOMEN + `8` `v2.4.0` `OPTG=5` incl. `f32harin` + `8` `v2.3.0` `M1-POS` + `9` `v2.3.0` `S2`, `SWG_ADMIT` unset, `SWG_FALLBACK=none`): **`118/118` cross-host output files** 100% byte-identical vs both the attested local serial oracle (`013bcd2f…`) AND the pinned reference oracle (`bbd80445…`).
  - **Direct release entries:** `swg-serve` (`crc32=b41bc252`) and `batch_fp_tool` 2-slot (`sha256=df85dded…`) PASS under release `admission=gpu-validated`.
  - **Sanitizers & binary audit:** **`15/15` `compute-sanitizer`** runs (`memcheck`/`racecheck`/`synccheck` across `m3_komen_cart_fullphys`, `m3_komen_nstat_sl`, `m3_nstat_dyndep_hotstart`, `m4_unstruct_fullphys`, `v23_san_obs_diffr`) = **`0/0/0` errors**; **`4/4` native CUDA 13.1 DSOs** (`rel_strict`, `rel_prod`, `val_strict`, `val_prod`) = **`0` spills / `0 B` local memory / `0` PTX / `0` release mutants**.
- **Public Stability Contracts (`tests/contracts/test_v2_contracts.py`):** **`819/819`** offline unit/mutation probes + live CPU & CUDA release binary verification across `swg_run.jsonl` (admitted `0`, fallback `1`, refused `-4`), `swg-serve/1` NDJSON sessions, and `docker/Dockerfile` static lint.

---

## 3. Historical Fail-Closed Safety Control (`m1b_spherical` in `v2.0.0`–`v2.2.0`) & Current `v2.4.0` Controls

SWAN_GPU's feature gate never silently approximates an unvalidated option combination. During the historical `v2.0.0`–`v2.2.0` community validation snapshot, the live fail-closed control was **`m1b_spherical`** (spherical coordinates `KSPHER=1` combined with default stationary `PROPSC=2` `SORDUP`, promoted in `v2.3.0`). In `v2.4.0`, active release negative controls verify fail-closed refusal across `IQUAD=51 × NSTATC=1|ICOND=4|KOMEN`, `KSPHER=1 × IQUAD=51|PROPSC=3`, `GEN3 KOMEN` with `IQUAD=0` (`m1pos`), `AGROW`, or `DRAG FIT`, `OPTG=5` with `WAVAGE>0`, `VARFR`, or `LADDS=1`, `m1b_sbot_obstacle` (`LADDS=1`), `slancur` (`ICUR=1`), `prod` DSOs, and unsealed CUDA architectures:

| Mode | Environment | Authoritative Witness & Measured Result `[M]` |
|---|---|---|
| **Strict Fail-Closed** | `SWG_BACKEND=cuda SWG_FALLBACK=none` | Cleanly refused before GPU dispatch: `swg_run.jsonl` records `advance_status = -4`, `gpu_admitted = false`; `PRINT`/`Errfile` record terminating error (`no norm_end`, `0` scored outputs; SWAN Fortran terminates gracefully with shell `rc = 0`). |
| **Seamless Fallback** | `SWG_BACKEND=cuda SWG_FALLBACK=cpu` | Cleanly routed to embedded SWAN 41.51 Fortran solver: `swg_run.jsonl` records `backend = "fortran"`, `advance_status = 1`, `norm_end` present, and **`4 / 4` output files byte-identical** to pristine serial SWAN 41.51. |

See the full [Feature Coverage Matrix](feature-matrix.md) and [Release Policy](release-policy.md) for every admitted combination.

---

## 4. FAQ: FP32 vs FP64 Precision, Convergence & Triads {#precision-convergence-triads-faq}

Common technical questions from the SWAN modeling community, answered strictly from committed repository receipts (`[M]` measured, `[U]` unmeasured):

### How accurate is SWAN's default FP32 (`REAL*4`) versus FP64 (`REAL*8`)?

- Official SWAN 41.51 defaults to single precision (`REAL*4`) with explicit `DOUBLE PRECISION` intermediates at selected numerical sites (see [Architecture](architecture.md)). Release CUDA `swangpu` reproduces pristine serial `REAL*4` SWAN 41.51 (`gfortran -O`, no FMA contraction) with **`0` IEEE-754 bit differences** on every validated path.
- Separately, a committed CPU precision sensitivity receipt in `tests/v4_prod/v4_bands.json` (anchor **`A3_crossing_swell_dia_triads`**, `haringvliet01`: crossing swell + `IQUAD=2` DIA + `ITRIAD=5` DCTA triads + `SORDUP`) compares pinned `serial32` (`bbd804459840…`, `REAL*4`, `gfortran -O`) against `ref64` (`91ce1915c126…`, `-O -fdefault-real-8 -fdefault-double-8`) `[M]`:
  - Both `serial32` and `ref64` stopped at **iteration `18`**.
  - Across **`4,999` energetic points**, the maximum difference in spectrum-integrated `Hs` was **`0.0005042 m`** (`5.042 × 10⁻⁴ m`, point `3719`), and the RMS difference was **`0.00002764 m`** (`2.764 × 10⁻⁵ m`).
  - The receipt pins both executable SHA-256 hashes, precision checks (`share_not_f32`: `0.0` vs `1.0`), and hotfile digests (`b11fb79da880…` vs `a59670e465d0…`).
- *Scope note:* This is a deck-specific CPU sensitivity result (from a `PROPOSED` diagnostic band file) and is distinct from SWAN_GPU's strict release tolerance (`0` bit differences vs serial `REAL*4` SWAN 41.51).

### Can iterative convergence (stopping iteration) change?

- SWAN's stopping test (`SWSTPC` / `NUM STOPC`) ends a stationary solve either when the fraction of converged wet points reaches the target percentage (`npnts`, e.g., `99.5%`) or when the iteration cap (`mxitst`) is hit. Committed records illustrate both regimes `[M]`:
  - **Threshold stopping (1-point margin cliff):** In the pinned `haringvliet01` serial record, convergence reaches **`99.48%`** (`4,973 / 4,999` wet points) at iteration `17` against the **`99.50%`** target — one wet point shy of stopping (`docs/KERNEL_DESIGN.md:429`) — and finishes at **`99.62%`** at iteration `18` (`tests/cases/haringvliet01/case.json`: `iterations: 18`, `accuracy_log_last: [99.62, 99.5]`).
  - **Iteration-cap stopping:** In the two public triad validation decks (`tests/cases/m1b_nl_triad/case.json` for DCTA and `tests/cases/m1b_nl_triad_lta/case.json` for LTA, both `NUM STOPC 0.005 0.01 0.005 99.5 STAT 12`), both runs hit the **`STAT 12`** iteration cap before reaching `99.5%`, finishing at **`80.23%`** (DCTA) and **`81.34%`** (LTA) vs **`99.5%`** after `12` iterations.
- *Diagnostic practice:* Always report **iteration count, achieved percentage, and target percentage together**. When diagnosing a discrepancy across compilers or precisions, compare **forced-iteration fields** (fixed `mxitst`) separately from **free-stopping** runs so a 1-iteration stopping shift is not mistaken for per-sweep drift. Because strict CUDA `swangpu` preserves exact serial bit-identity, it stops on the exact same iteration and achieved percentage as serial SWAN 41.51.

### Were the DCTA, LTA, and SPB triad formulations tested in isolation?

- **DCTA (`ITRIAD=5`) and LTA (`ITRIAD=1`) — `gpu-validated`:** In [`docs/site/data/community_validation.json`](data/community_validation.json), both `m1b_nl_triad` (DCTA) and `m1b_nl_triad_lta` (LTA) ran on the shipped release `sm_61` binary (`libswg=706ee83650dc`, `SWG_FALLBACK=none`, `SWG_ADMIT` unset) and matched pinned serial SWAN 41.51 with **`4 / 4` byte-identical output files** and **`0` bit differences** each (`1,821,312` `AC2` float32 words, `17,391` `MAT` float32 words, and `60` table values per deck) `[M]`. Both decks also include **DIA quadruplets (`IQUAD=2`)** and **depth-induced breaking (`ISURF=1`)**, with whitecapping and bottom friction disabled (`OFF WCAP`, `IBOT=0`).
- **SPB (`ITRIAD=2`) — `gpu-implemented` (validation builds only):** Committed test case `tests/cases/m3_ext_triad_spb` runs `TRIAD SPB` (`ITRIAD=2`) with `BREAKING CONSTANT` (`ISURF=1`) and `OFF WCAP` / `OFF QUAD`. In `features.yaml`, `triads.itriad=2` is classified as **`gpu-implemented`** (admitted on the GPU only in validation builds under `SWG_ADMIT=implemented`; release builds route it fail-closed to SWAN 41.51's embedded Fortran solver).
- **Unmeasured scope `[U]`:** Release-GPU parity for SPB (`ITRIAD=2`) and a three-way isolated (triads-only, breaking-off) GPU comparison across DCTA, LTA, and SPB remain unmeasured `[U]`.

---

## 5. GPU Generation & Inverse Bathymetry Scaling

For full measured comparisons between **GTX 1080 Ti (`sm_61`, release `gpu-validated`)** and **RTX 5090 (`sm_120`, 33.7 GB, release-validated; timings from the development validation build)** — including operational `12×` parent→nest (`11.05 s` = `64.7×` `[I]` on GTX 1080 Ti release vs `3.54 s` = `202.2×` `[I]` on the RTX 5090 development build, a `3.12×` cross-host GPU speedup; both `[I]` ratios vs the `714.88 s` `12×` single-pair serial equivalent), `5`-basin RTX 5090 hosted `swangpu` (`5/5` bit-exact hotfiles vs serial) and separate persistent `swg-serve` warm solve-only latency (`49×–164×` vs local host serial), and scope-separated kernel vs zero-disk-I/O inverse bathymetry workflows (`FIX-WD-5 B=64` `5.79 s`, `TNF-MART-5 B=100` `42.62 s`) — see [Benchmarks & Fidelity](benchmarks.md).

---

## 6. Reproducing the Validation Suite & Charts

All validation data lives in [`docs/site/data/community_validation.json`](data/community_validation.json) and can be regenerated end-to-end using standard-library Python only (both relative and absolute paths are resolved cleanly before entering case directories):

```bash
# 0. Run built-in negative/positive self-tests (witness, payload, receipt, chart & PNG checks)
python3 -I scripts/community_validation.py --selftest
python3 -I docs/site/scripts/render_v2_charts.py --selftest

# 1. Run all 14 release CUDA decks + 1 live fail-closed control vs pinned serial SWAN 41.51
python3 -I scripts/community_validation.py \
  --oracle oracle/build/serial/swan.exe \
  --swangpu build/cuda/host/swangpu \
  --data-root "$SWG_DATA" \
  --rtx5090-dir "$RTX5090_RECEIPTS_DIR" \
  --out docs/site/data/community_validation.json

# 2. Render the 5 render_v2_charts.py charts (hero + 4 community validation; SVG + high-DPI PNG, full reconciliation & PNG checks)
python3 -I docs/site/scripts/render_v2_charts.py
```
