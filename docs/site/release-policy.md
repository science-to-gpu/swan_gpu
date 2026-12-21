# Release Policy, Versioning & Licensing

---

## 1. Versioning Scheme (SemVer + SWAN 41.51 Target)

SWAN_GPU follows **Semantic Versioning (`vMAJOR.MINOR.PATCH`)** anchored to upstream **SWAN 41.51** (`swan4151.tar.gz`, SHA-256 `325c229f3dde0b812db4ec9ae6fa1cd4086d2109562c389576590ce8f94b26bb`):

| Milestone | Scope | Key Guarantees |
|---|---|---|
| `v1.0.0` *(initial Stage-1 public release; superseded by `v2.0.0`)* | First `strict` `sm_61` row promotion (`22` rows): regular Cartesian & spherical grids, `BSBT`/`SORDUP`, stationary full physics (`M1-POS`), nonstationary transport, `swg-serve` `12×` nesting, `FullPhysEngine` inverse bathymetry. | Historical; every guarantee is carried and extended by `v2.0.0`. |
| **`v2.0.0`** *(Full Option Accounting & Batch Serving)* | All `128` SWAN 41.51 option values accounted for (`47` gpu-validated + `74` gpu-implemented + `7` host-io, `0` gaps), `swg-serve` v2 batched hourly serving with dynamic per-hour `wet_mask`, hero batch-parallelism benchmark, `sm_120` promotion via one-shot release slot (`SWG_VALIDATED_CUDA_ARCHS` = `61;120`; `sm_120` hero card measured on the release slot `[M]`: `1,079.2×` peak batched throughput), `prod` FP profile parked. | `34` explicit `features.yaml` rows (`47` census values) `gpu-validated` with `0` bit differences vs pristine serial SWAN 41.51 (`strict` FP, `sm_61` + `sm_120`), `0` spills, `0` loop allocations; `74` `gpu-implemented` rows bit-exact in validation builds and fail-closed (embedded Fortran solver) in release builds. |
| **`v2.1.0`** *(SMEM `DISSURF`, Heterogeneous `G=B` Batching & GPU `SPECOUT`)* | SMEM-resident `DISSURF` fast path (`dsxs_fast`, `95/94` regs `NoDia`, `96/96` `DIA`, `0` spills), `swg-serve` v4 heterogeneous multi-depth/multi-mask `G=B` batching (`0` CUDA graph rebuilds, `0` solve-loop device allocations, pipelined multi-thread prep), arbitrary-point `POINTS` + `SPECOUT SPEC2D ABS\|REL` GPU stream extractor (`VaDens`, `INRHOG=0`, `OFAC=1`), committed-evidence precision/convergence/triads FAQ, and hardened read-only chart & doc verification. | `0` IEEE-754 bit differences vs pinned serial SWAN 41.51 (`v4` oracle gate: `63` raw C1 + `21` MAT checks; 12-h `ABS` parent `0 / 3,670,830` SPECOUT byte diffs & `0 / 3,404,700` MAT bit diffs plus separate 2-h `REL` `0` byte diffs); timed 16-h `with_dissurf` GPU regression `8.94 s` vs `52.00 s` / `101.48 s` (`5.82×` / `11.35×`, `sm_61` `[M]`, RTX 5090 `v2.1` timings `[U]`); unchanged `47` `gpu-validated` / `74` `gpu-implemented` / `7` `host-io` admission boundary. |
| **`v2.1.1`** *(Single-Source `VERSION` Release Guard & Site Sync)* | Establishes root `VERSION` as the single source of truth for the active release version, synchronizes all public release titles, headers, and BibTeX metadata, enforces fail-closed version consistency in `check_docs.py` and the public release exporter, and documents all `v2.1.0+` `swg-serve` v4 / `dsxs_fast` / GPU `SPECOUT` capabilities across the GitHub Pages site. | Zero solver or admission changes vs `v2.1.0`; fail-closed version consistency enforced across `VERSION`, `README`, `CHANGELOG.md`, `docs/site/`, and `RELEASE_MANIFEST.json`. |
| **`v2.2.0`** *(Exact 4-Wave WRT/XNL Physics `IQUAD=51/52/53` Promotion)* | Promotes `quadruplets.iquad = 51, 52, 53` to `gpu-validated` (`50` gpu-validated + `71` gpu-implemented + `7` host-io = `128`, `37` explicit `features.yaml` rows) via the zero-global-scratch 2-Ring SMEM kernel (`914,472 B/pt` = `893.0 KiB/pt → 0 B/pt`, `13.5 KiB` SMEM, `64` regs, `0` spills / `0` PTX across `4/4` DSOs on both `sm_61` & `sm_120`, `88,016 B` opt-in SMEM verified on `sm_120`) and pre-sweep whole-grid hoisting fused into `M1-POS` (`kSmemMemnl4`). | `0` IEEE-754 bit differences vs pristine serial SWAN 41.51 (`bbd80445` & attested `013bcd2f`, `56/56` cross-host exact) across `14/14` crown decks (`56/56` files), `10/10` S2 + `4/4` M1-POS (`16/16` slots), `3/3` release-strict `IQ51–53`, `11,880` direct Fortran `XNL_MAIN` `.o` words, and `72/72` Haringvliet sweeps (`+0.07%`/`+0.40%`), plus `0` diffs across `66,240` CUDA-vs-CPU-2Ring words and `11,161,116` `100×100` E2E CUDA-arm bins, `21/21` mutants killed, `0/0/0` `compute-sanitizer` on both cards; RTX 5090 `sm_120` `[M]` `7,823×` per-point vs serial median (`3.537 µs/pt`, `7,530×` vs fastest trial, `33.1×` vs legacy CUDA; `100k`: `4.832 µs/pt` median, `3.617–5.204 µs/pt` range, E2 `3.586 µs/pt`) & `49.75×` per `pure_iter` vs legacy GPU (`65.86 ms/iter`), GTX 1080 Ti `sm_61` `[M]` `1,483×` per-point vs serial (`36.41 µs/pt`; `d9b3139`: `36.21 µs/pt`, `39.41×`) & `38.96×` per `pure_iter` vs legacy GPU (`0.396 s/iter`); defense-in-depth fail-closed refusal for S2-only, `xnl4v5.cfg`, `fast`/`lag`, and `prod`. |
| **`v2.3.0`** *(Nonstationary Full Physics, Spherical `DIA`/`SORDUP`, Obstacles & Diffraction, `swg-batch` & `SWG-VIZ/1`)* | Promoted `6` additional explicit rows (`init.icond=4`, `depth.dyndep=1`, `propagation.itfre=1`, `propagation.scheme=PROPSC=3`, `obstacles.numobs=>0`, `diffraction.idiffr=1`) to `gpu-validated` (`56` gpu-validated [`43` explicit rows] + `65` gpu-implemented + `7` host-io = `128`, `0` gaps) plus stationary spherical `DIA` (`IQUAD=2`) & spherical `SORDUP` (`PROPSC=2`); shipped pure-stdlib `tools/swg-batch` (`swanrun`, resumable `run --mode auto\|serve\|cli`, `compare`, `selftest`) and bundled `tools/swg_viz/` (`SWG-VIZ/1`). | Historically shipped with `0` bit diffs on `sm_61` `[M]`, offline `sm_120` cubin audit `[M]`, and inferred `[I]` / unmeasured `[U]` `sm_120` parity; in `v2.4.0`, all `6` rows and spherical `DIA`/`SORDUP` were executed natively on RTX 5090 (`sm_120`) and upgraded to 100% native `[M]` (§3). |
| **`v2.4.0`** *(Unstructured Meshes `OPTG=5`, `GEN3 KOMEN`, 100% Native Dual-Arch `sm_61`+`sm_120` Proof, `v2.x` Stability Contracts & `docker/Dockerfile`)* | Promotes `3` additional explicit rows (`grid.type=unstructured` `OPTG=5` within `unstruct_release_scope`, `wind.iwind=3` `GEN3 KOMEN`, `whitecapping.iwcap=1` `WCAP KOMEN`) to `gpu-validated` (`59` gpu-validated [`46` explicit rows] + `62` gpu-implemented + `7` host-io = `128`, `0` gaps); ships additive-only `v2.x` stability contract tests (`tests/contracts/test_v2_contracts.py`, `819/819` + live CPU/CUDA), reproducible `docker/Dockerfile` (`SWG_CUDA_ARCH=<arch>`), and `scripts/bench_p1_s2_xnl.py`. | **All `59/59` `gpu-validated` values (`46/46` explicit rows) are 100% natively measured `[M]` on BOTH `sm_61` (GTX 1080 Ti) AND `sm_120` (RTX 5090, CUDA 13.1, commit `ea4f9f6`, receipts `b23a5191d0cf…` & `5bc43ef548d7…`)**: `29/29` post-flip release promotion decks (`118/118` cross-host output files byte-exact vs `013bcd2f…` & `bbd80445…`), direct release `swg-serve` & `batch_fp_tool`, `15/15` `compute-sanitizer` (`0/0/0`), `4/4` native CUDA 13.1 DSOs `0` spills / `0` lmem / `0` PTX / `0` release mutants — closing the historical `v2.3.0` `[I]/[U]` `sm_120` caveat. Honest `[M]` speeds published across both cards (incl. slower `B=1` small-grid paths). |
| **`v3.0.0`** *(GPU-Native Differentiable SWAN `libswg_adjoint.so` & `AdjointEngine`)* | Initial release of the reverse-mode adjoint library built by default in Release FP32 as a separate library (`libswg_adjoint.so`, `SWG_BUILD_ADJOINT=ON`, `SONAME=libswg_adjoint.so.1`, exact `13` `swg_adj_*` C99 symbols in `src/adjoint/abi/adj_capi.h`) + lazy-loaded Python `swg_batch.AdjointEngine` (`mode="discrete"` & `mode="dia_implicit"`), while keeping the forward option census unchanged (`59` gpu-validated + `62` gpu-implemented + `7` host-io = `128`, `0` gaps). | **`7+7+2` forward cubins bit-identical** on both `sm_61` and `sm_120` (`0 / 5,301,504` replay diffs vs pinned `bbd80445` on `sm_61` and attested `013bcd2f` on `sm_120`), `0` RPATH/PTX/spills, `6/6` `compute-sanitizer` `0` errors & `20` repeated/permuted GPU backwards (`0` bit diffs) on both cards, `130+130 UBSan+12` CPU `pybridge` PASS on both hosts; `44/44` CPU FP64 (dev host) anchor blocks (`352` pairs); `B4` on `sm_61` (`43 PASS / 63 UNSCORED / 0 FAIL`, max `1.613%`; historical `47/48` `7.70%` note); coastal reefs `2.62×–3.44×` (`sm_61`) & `3.31×–3.72×` C/Py (up to `4.32×` `s2_cuda`, `sm_120`); **synthetic twin** 2D reef inversion (`G5-lite`, `sm_61`, noise-free SWAN obs, 16-param reef) `92.3%–96.3%` depth RMSE drop / `0.0` crest error (`6/6` vs `0/3` equal forward-eval FD; adjoint took `2.25×–3.14×` longer wall time on `N_p=16`); `haringvliet01` experimental (`s2_cuda` `7.96×`/`8.32×`, same `4.03 s` reverse on `sm_120` `B=8` vs slower C/Py forward denominator), `VARWI` GPU & `LTA` `sm_120` `[U]` (promoted in `v3.1.0`), `ift`/`IQUAD=51–53`/`prod`/argmax fail-closed refused, `torch_op`/`jax_op` `FRAMEWORK_VERIFIED=False`. Archived `v3.0.0` technical report (`10.5281/zenodo.25478016`) & replication data (`10.5281/zenodo.25478041`). |
| **`v3.1.0`** *(Differentiable SWAN Accuracy, Persistent Engine, Ready-Queue Backward & Dual-Card `VARWI`/`LTA`/`B4`)* | Upgrades `libswg_adjoint.so` with `0` forward edits and frozen `SWG_ADJ_ABI_VERSION=1` (`13` C99 exports, unchanged `59` gpu-validated + `62` gpu-implemented + `7` host-io = `128`): selective stability-thresholded shift (`r=0.50`, `dia_implicit`) + 32-bit DIA frequency IDs (`40,000` tested), persistent `SwgAdjEngine` + persistent ready-queue backward (`483` vs `24,252` launches, `13.98` vs `27.58 GB` D2D on `haringvliet01 B=8`), dual-card `[M]` promotion of spatial `VARWI=1` GPU wind, `ITRIAD=1` `LTA` (incl. `B>1, G=1` fix), and `B4`, plus bundled release-hygiene & contract fixes (desktop fixture scrub, `+11` exporter telemetry guards, `SWGPST`/`-4`/`v2.x & v3.x` contract docs at `1059/1059` probes, public-only `docs.yml` guard). | **`7+7+2` forward cubins bit-identical** on `sm_61` (`2c18bde5dbda`) & `sm_120` (`785764eb32eb`), `0 / 5,301,504` replay diffs, `0` RPATH/PTX/spills, `6/6` sanitizers `0` & `6/6` reuse checks PASS on both cards, `130+130 UBSan+12` CPU `pybridge` on both hosts; `r=0.50` cuts compact `komen25 K=10` `TM01` bias `499×` (`+0.0043%` Gauss / `0.0087%` unif) and `westh25 K=15` `10.4×` (`-0.1424%` / `-0.2673%`), `G2 <= 1.96e-15`/`2.17e-15` (CPU FP64 both hosts), `4/4` GPU matched-$K$ `0/48,384` diffs & `L2 <= 1.22e-7` (both cards); reefs `2.12×–3.38×` (`s2` `2.13×–3.38×`, `sm_61` `6/6` G6 PASS) & `3.20×–3.73×` C/Py (`s2` `3.18×–3.83×`, `sm_120` all `6/6 <= 6.76×` vs `8.0×` ADR-0009 bar; `5/6` under tightened `6.5×/1.05×` bar -> `g6_capi_sm120.json` `passed: false` on experimental `haringvliet01 B=8` `s2=6.76×` / C untaped `1.140×`, `82.7%` of `+384.8 ms` gap eliminated); **`VARWI` & `LTA` (`9/9` + neg control, `L2 <= 1.811e-7`) + `B4` (`43P/63U/0F`, max `1.613%`) `[M]` on BOTH `sm_61` & `sm_120`**; synthetic-twin `G5-lite` re-verified `6/6` on `sm_61` (`92.2%–96.3%` depth drop, `0.0` crest error, `2.26×–3.09×` FD wall on `N_p=16`; `sm_120` `[U]`); `44/44` anchors CPU FP64 dev host `[M]`; `haringvliet01` experimental (`PHILIM`); `ift`/`IQUAD=51–53`/`prod`/argmax refused; `torch_op`/`jax_op` `FRAMEWORK_VERIFIED=False`. |
| **post-`v3.1.0`** *(Incremental Validated Expansions)* | Row-by-row promotion of `gpu-implemented` rows to `gpu-validated` after critic-passed oracle evidence; promotion of additional CUDA architectures (e.g., `sm_80`/`sm_89`/`sm_90`) into `SWG_VALIDATED_CUDA_ARCHS` after native release-slot receipts and independent review; live PyTorch/JAX framework qualification & Mode-A IFT certification for Differentiable SWAN. | Backwards-compatible additive-only `v2.x` / `v3.x` `swg_run.jsonl` and `swg-serve/1` protocols (`tests/contracts/test_v2_contracts.py`, `1059/1059` probes) and frozen `SWG_ADJ_ABI_VERSION=1` C99 adjoint ABI; every newly promoted row passes full `V0–V5` oracle parity and independent review. |

---

## 2. Two-Repository Clean Release Workflow

Development happens in an internal working repository with full engineering history, experiment ledgers, and verification harnesses. Public releases are exported cleanly to **`https://github.com/science-to-gpu/swan_gpu`** by the internal release-export pipeline:

1. **Snapshot via `git archive`:** Exports only tracked source, build, test, documentation, and license files from the tagged release commit.
2. **Strip internal dev artifacts:** Removes internal agent metadata, git hooks, host-specific overrides, and internal dev runbooks before packaging.
3. **Promote public README & verify licensing:** Promotes `README_PUBLIC.md → README.md`, confirms verbatim `LICENSE` (`GPL-3.0-or-later`) and `NOTICE` (Delft University of Technology attribution) are present.
4. **Fail-closed secret & private-data audit:** Scans every file in the exported tree and refuses to complete if any secret token, private key, LAN IP, or developer-machine path is detected.
5. **Verify single-source `VERSION` & emit `RELEASE_MANIFEST.json`:** Enforces fail-closed parity across root `VERSION`, `README.md` line 1, and `RELEASE_MANIFEST.json`, and records release version, source commit SHA, pinned SWAN 41.51 tarball SHA-256, validated CUDA architectures, and export file count/digest.

Published git tags are immutable and never moved; occasional owner-authorized documentation or offline post-processing tool additions (with zero changes to `src/`, `host/`, `features.yaml`, or `VERSION`) may land on `main` between numbered releases and are bundled into the next tagged release.

---

## 3. Mandatory Validation Gates Before Any Tag

No feature row is promoted to `gpu-validated` and no public version is tagged unless every gate passes on a clean checkout:

- **Oracle Parity (`V0–V3`):** `0` bit differences vs pristine serial SWAN 41.51 (`swgcmp --mode strict`, `gate_m1b_admit_promote.sh`, `gate_fast.sh`).
- **Build & Sanitizer Hygiene:** Clean `-Werror` builds (`cpu`, `cpu-asan`, `cuda`, `debug`), `0` register spills / `0 B` stack / `0 B` lmem (`-Xptxas=-warn-spills,-warn-lmem-usage,-Werror`), `0` embedded PTX (`cuobjdump -lptx`), `0` `compute-sanitizer` `memcheck`/`racecheck` errors.
- **Fail-Closed Negative Proofs:** Release binaries must refuse every unvalidated row, unfixtured combination, unsealed CUDA arch, and parked `prod` DSO.
- **Validated CUDA Architectures (`SWG_VALIDATED_CUDA_ARCHS` = `61;120`) & Native Hardware Proof Policy:** `gpu-validated` evidence is architecture-scoped. `sm_61` (GTX 1080 Ti) and `sm_120` (RTX 5090) are validated:
  - **100% Native Dual-Architecture Proof in `v2.4.0` (ALL `59/59` `gpu-validated` values natively `[M]` on BOTH `sm_61` and `sm_120`):**
    - `v2.0.0` (`34` explicit rows, hero batch scaling & `456/456` release slot) and `v2.2.0` (Exact 4-Wave WRT/XNL `IQUAD=51/52/53`) were verified natively on both `sm_61` and `sm_120` `[M]`.
    - Historical `v2.3.0` initially shipped its `6` newly promoted rows (`init.icond=4`, `depth.dyndep=1`, `propagation.itfre=1`, `propagation.scheme=PROPSC=3`, `obstacles.numobs=>0`, `diffraction.idiffr=1`, plus stationary spherical `DIA`/`SORDUP`) with measured `sm_61` `[M]`, offline-audited `sm_120` cubins `[M]`, and inferred `[I]` / unmeasured `[U]` `sm_120` parity.
    - **In `v2.4.0` (commit `ea4f9f6`, CUDA 13.1, receipts `v24_sm120_proof_summary.json` sha256 `b23a5191d0cf…` and `audit_release_sm120.json` sha256 `5bc43ef548d7…`), ALL `6` historical `v2.3.0` rows AND ALL `3` newly promoted `v2.4.0` rows (`grid.type=unstructured` `OPTG=5`, `wind.iwind=3`, `whitecapping.iwcap=1`) ran natively on RTX 5090 (`sm_120`) `[M]`:** `29/29` post-flip release promotion decks (`118/118` cross-host output files 100% byte-exact vs attested `013bcd2f…` and pinned `bbd80445…`), direct release `swg-serve` (`crc32=b41bc252`) & `batch_fp_tool` 2-slot (`sha256=df85dded…`), `15/15` `compute-sanitizer` (`0/0/0`), and `4/4` native CUDA 13.1 DSOs (`0` spills / `0 B` local memory / `0` PTX / `0` release mutants) — closing the historical `v2.3.0` `[I]/[U]` caveat completely.
  - **Mandatory native hardware proof rule:** Native hardware gate execution remains mandatory whenever **adding** a CUDA architecture to `SWG_VALIDATED_CUDA_ARCHS` or **changing architecture-sensitive device kernels**. A strict build for any CUDA architecture outside `SWG_VALIDATED_CUDA_ARCHS` caps every `gpu-validated` row at `gpu-implemented` (release builds then run the embedded Fortran solver).
  - **Container distribution policy (`docker/Dockerfile`):** SWAN_GPU ships a reproducible multi-stage container build recipe (`docker/Dockerfile`, `SWG_CUDA_ARCH=<arch>`) rather than untested prebuilt multi-arch fatbins, preserving upstream SWAN 41.51 GPL-3.0 SHA-256 tarball verification and strict per-architecture native parity (`SWG_VALIDATED_CUDA_ARCHS="61;120"`).
- **Documentation & Link Integrity:** `python3 -I docs/site/scripts/check_docs.py` (`0` broken links, valid XML SVGs, cross-checked against `benchmarks.json`) and `mkdocs build --strict`.

---

## 4. License, Copyright & Upstream Attribution (`GPL-3.0-or-later`)

**SWAN_GPU is free software distributed under the GNU General Public License, version 3 or later (`GPL-3.0-or-later`).**

Because SWAN_GPU ports SWAN 41.51 numerical algorithms with source-level provenance and integrates with SWAN 41.51's Fortran front end, the entire port inherits and strictly respects SWAN's copyleft license:

> **Upstream Software:**
> SWAN (Simulating WAves Nearshore), version 41.51
> Copyright © 1993–2024 Delft University of Technology
> Faculty of Civil Engineering and Geosciences, Environmental Fluid Mechanics Section
> P.O. Box 5048, 2600 GA Delft, The Netherlands
> Official website: <https://swanmodel.sourceforge.io/>
> License: GNU General Public License, version 3 or later (`GPL-3.0-or-later`)

- Full license text: [`LICENSE`](https://github.com/science-to-gpu/swan_gpu/blob/main/LICENSE)
- Attribution & upstream notice: [`NOTICE`](https://github.com/science-to-gpu/swan_gpu/blob/main/NOTICE)
- Pristine upstream source tarball is **not vendored**; users fetch and verify it directly via `scripts/fetch_swan.sh` and [`oracle/SHA256SUMS`](https://github.com/science-to-gpu/swan_gpu/blob/main/oracle/SHA256SUMS).

---

## 5. Citing SWAN & SWAN_GPU

When publishing results generated with SWAN_GPU, please cite **both** the upstream SWAN model (Booij et al., 1999; Ris et al., 1999; SWAN Team, 2024) and this GPU port:

```bibtex
@article{booij1999swan,
  title   = {A third-generation wave model for coastal regions: 1. Model description and validation},
  author  = {Booij, N. and Ris, R. C. and Holthuijsen, L. H.},
  journal = {Journal of Geophysical Research: Oceans},
  volume  = {104},
  number  = {C4},
  pages   = {7649--7666},
  year    = {1999},
  doi     = {10.1029/98JC02622}
}

@software{swan_gpu_v3,
  title   = {SWAN\_GPU: Bit-Exact Ahead-of-Time CUDA GPU Port and Differentiable Adjoint Engine for SWAN 41.51},
  author  = {{science-to-gpu contributors}},
  version = {3.1.0},
  year    = {2026},
  url     = {https://github.com/science-to-gpu/swan_gpu},
  license = {GPL-3.0-or-later}
}
```

For the archived `v3.0.0` Differentiable SWAN technical report and replication package, see Zenodo DOIs [10.5281/zenodo.25478016](https://doi.org/10.5281/zenodo.25478016) and [10.5281/zenodo.25478041](https://doi.org/10.5281/zenodo.25478041).
