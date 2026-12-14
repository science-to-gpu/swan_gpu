# Changelog

All notable public releases of **SWAN_GPU** (ahead-of-time CUDA/CPU port of **SWAN 41.51**, Copyright © 1993–2024 Delft University of Technology, licensed under `GPL-3.0-or-later`) are documented here.

Every performance and fidelity figure is labeled `[M]` (measured — stating whether the baseline is pinned serial SWAN 41.51 `gfortran -O`, tarball SHA-256 `325c229f3dde…`, or an internal GPU baseline), `[I]` (inferred ratio), or `[U]` (unmeasured).

---

## [v2.1.1] — 2026-12-14

### Release Hygiene & Documentation
- **Single-source `VERSION` release guard:** Added root [`VERSION`](VERSION) (`v2.1.1`) as the single source of truth for the active release version, synchronized all public current-release titles, headers, option-accounting banners, and BibTeX metadata (`README`, `docs/site/index.md`, `llms.txt`, `llms-full.txt`, `feature-matrix.md`, `ai-agent-guide.md`, `release-policy.md`, `getting-started.md`, `user-manual.md`, `benchmarks.md`, `architecture.md`), and enforced fail-closed version consistency across `VERSION`, `README`, `docs/site/`, `CHANGELOG.md`, and `RELEASE_MANIFEST.json` in `docs/site/scripts/check_docs.py` and the public release exporter.
- **GitHub Pages documentation for `v2.1.0+` features:** Documented `swg-serve` v4 heterogeneous multi-depth/multi-mask (`G=B`) batching, pipelined multi-thread serving, arbitrary-point `POINTS` + `SPECOUT SPEC2D ABS|REL` GPU stream extraction, and the SMEM-resident `DISSURF` fast path (`dsxs_fast`) across `docs/site/inverse-and-nesting.md`, `docs/site/architecture.md`, `docs/site/ai-agent-guide.md`, `docs/site/llms.txt`, `docs/site/llms-full.txt`, `docs/site/index.md`, and `docs/site/benchmarks.md`.

---

## `v2.1.0` — SMEM-Resident `DISSURF`, Heterogeneous `G=B` Batching & GPU `SPECOUT`

### Performance & Batch Serving (`swg-serve` & `libswg`)
- **SMEM-resident `DISSURF` fast path (`dsxs_fast`):** Eligible full-circle (`FULCIR != 0`) `LADDS=1` decks with `ISURF >= 1`, `IFRSRF=0`, no dynamic-depth frequency shift (`DYNDEP+ITFRE`) or S&L (`PROPSC=3`), and no unaliased extra `ADDDIS` targets beyond `DISSURF` (`JDSXS`) and SWAN's permanent `JDISS`/`JLEAK` now execute inside the shared-memory-resident `M1PosFast` kernel (`NoDia`: `95` registers `WarpLane` / `94` `BlockLane`, `20` / `5` blocks per SM on `sm_61`; `DIA`: `96/96` registers; `0` register spills, `0` extra shared-memory bytes) rather than the `211`–`215`-register generic `ADDDIS` kernel (other `DISSURF` / `ADDDIS` combinations remain on the generic path).
  - *Timed GPU regression (`sm_61` `[M]`):* On a 16-hour multi-depth `with_dissurf` benchmark on GTX 1080 Ti, auto-tiled `swg-serve` runs in **`8.94 s` (`558.8 ms/hour`)** — **`5.82×` faster** than 4-stream generic `ADDDIS` (`52.00 s`) and **`11.35×` faster** than 1-stream generic `ADDDIS` (`101.48 s`) — with **`0` MAT CRC mismatches against the generic GPU `B=1` baseline**. *(RTX 5090 `sm_120` `v2.1.0` timings are not yet archived in public benchmarks `[U]`.)*
  - *Serial oracle fidelity (`sm_61` `[M]`):* Separately, the `v4` oracle gate (`197/197` checks PASS) verified **`0` IEEE-754 bit differences** against pinned serial SWAN 41.51 (`bbd804459840…`) across `63` raw-state (`AC2`, `JDSXS`, `JDISS`, `JLEAK`, `QB`) C1 checks plus `21` separate MAT-5 checks (`65,024,310` floats, including CPU cases).
- **Heterogeneous multi-depth / multi-mask `G=B` batching + pipelined multi-thread `swg-serve`:** Packs hours with varying effective depth — via per-hour water levels (`wlev`) and wet/dry masks on a shared bathymetry fixed at `load_stage21` — plus per-hour winds and boundaries into a single VRAM-sized tile (`ndepth = max_tile`, auto-sized against free VRAM and a dynamic `/proc/meminfo`-bounded pinned host staging budget) while sharing one constant base-topology schedule — achieving **`0` CUDA graph rebuilds**, **`0` solve-loop device allocations**, parallel multi-thread host preparation (`prep_threads`), double-buffered pinned host-to-device transfers, and parallel MAT-5 output serialization.
- **Arbitrary-point `POINTS` + `SPECOUT SPEC2D ABS|REL` GPU stream extractor:** Added stream-ordered GPU (`CudaExtractor`) and CPU spectral extraction matching SWAN 41.51 `POINTS` + `SPECOUT SPEC2D ABS|REL` ASCII output for validated variance densities (`VaDens`, `INRHOG=0`, `OFAC=1`, `AFREQ` / `RFREQ`, exact header and formatting) with **`0` byte differences** against pristine serial SWAN 41.51 (`INRHOG=1` / `EnDens` is refused fail-closed), integrated into `swg-serve` for `v2.1.0`.
- **Fail-closed safety & negative-`DISSURF` verification:** Added non-finite fold/store guards across both fast and generic `ADDDIS` paths, strict refusal of unverified negative wet-cell `Ssurf` mismatches, and hardened staging hygiene in parent-nesting harnesses.

### Public Documentation & Verification Tooling
- **Reconciled public documentation, benchmark metadata & chart assets:**
  - Updated `SWG_ADMIT=implemented` examples in `docs/site/user-manual.md`, `docs/site/ai-agent-guide.md`, and `docs/site/llms-full.txt` to cite actual `gpu-implemented` rows from `features.yaml` (`ITRIAD=2`, `OPTG=3`, `ICUR=1`) instead of promoted `gpu-validated` rows (`IBOT=2/3`, `VARFR`).
  - Updated RTX 5090 (`sm_120`) card metadata and footnotes in `docs/site/data/benchmarks.json`, scoped the single-run footnote in `README`, updated `docs/site/scripts/generate_charts.py` and re-rendered `docs/site/assets/charts/speedup_single_run.{svg,png}` to match `SWG_VALIDATED_CUDA_ARCHS="61;120"`, and refreshed `docs/site/scripts/render_v2_charts.py` header notes.
- **Committed-evidence community FAQ:** Added a verifiable **FP32 vs FP64 Precision, Convergence & Triads FAQ** in the [Validation Suite](https://science-to-gpu.github.io/swan_gpu/validation/#precision-convergence-triads-faq) grounded strictly in committed repository receipts (`tests/v4_prod/v4_bands.json`, pinned case records, and `docs/site/data/community_validation.json`).
- **Hardened documentation & chart verifier:** `docs/site/scripts/check_docs.py` now runs strictly read-only against fresh renders in scratch for all 9 SVG + PNG charts (failing closed on missing `magick`, missing PNGs, or 1-pixel/1-byte drift), enforces `CMakeLists.txt` validated-architecture parity, verifies `SWG_ADMIT=implemented` examples against `features.yaml`, and protects historical measurement attributions with expanded negative self-tests.

---

## `v2.0.0` — Full Option Accounting, `sm_120` Promotion & Hero Batch Scaling

- **Complete `128 / 128` option accounting (`0` gaps):** `47` `gpu-validated` (`34` explicit `features.yaml` rows + `11` gated-off defaults + `2` implied) + `74` `gpu-implemented` (bit-exact in validation builds under `SWG_ADMIT=implemented`, fail-closed embedded Fortran fallback in release builds) + `7` `host-io` (`docs/FULL_RELEASE_MATRIX.json`).
- **Native `sm_120` (RTX 5090) release validation:** Promoted `sm_120` alongside `sm_61` (`SWG_VALIDATED_CUDA_ARCHS="61;120"`) via native release-slot verification, plus VRAM-saturated hero batch scaling (`1,079.2×` at `B=1024` on RTX 5090 and `96.5×` at `B=396` on GTX 1080 Ti `[M]`, `0` CRC mismatches across `4,100` CRC-verified copies out of `9,107` timed solves).
- **Dynamic per-hour `wet_mask` in `swg-serve`:** Verbatim SWAN 41.51 `CGBOUN`/`PVALID`/`VALIDBP`/`SEPARAREA` re-binding with zero GPU reallocation between hours.
- **14-deck Community Validation Suite & 9 publication charts:** `52 / 52` byte-identical output files, `144,417,640` float32 words, and `1,366` table values with `0` bit differences vs pristine serial SWAN 41.51 (`docs/site/data/community_validation.json`).

---

## `v1.0.0` *(superseded by `v2.0.0`)*

- Initial Stage-1 public release (`strict` FP, `sm_61`): regular Cartesian & spherical grids, `BSBT`/`SORDUP`, stationary full coastal physics (`M1-POS`), nonstationary transport, `swg-serve` `12×` operational nesting, and `FullPhysEngine` inverse bathymetry.
