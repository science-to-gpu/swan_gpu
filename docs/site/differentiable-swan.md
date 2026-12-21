# Differentiable SWAN (`libswg_adjoint.so` / `AdjointEngine`)

**SWAN_GPU `v3.1.0`** ships an upgraded GPU-native reverse-mode automatic differentiation (adjoint) library (**`libswg_adjoint.so`**, `SONAME=libswg_adjoint.so.1`, exact `13` `swg_adj_*` C99 ABI exports) and zero-copy Python/DLPack wrapper (**`swg_batch.AdjointEngine`**) implementing [ADR-0009](https://github.com/science-to-gpu/swan_gpu/blob/main/docs/adr/ADR-0009-differentiable-swan.md).

It computes exact gradients (`loss.backward()`-style sensitivities) through the stationary full-physics spectral SWAN solver (`M1-POS`) while leaving every forward solver binary and cubin 100% untouched (**`7+7+2` forward cubins bit-identical** in `libswgcore.a`, `libswg_host.so`, and `libswg_batch.so` on both `sm_61` and `sm_120`; **`0 / 5,301,504` spectral-bin replay diffs** vs pinned serial SWAN 41.51 `bbd80445` on `sm_61` and cross-host attested `013bcd2f` on `sm_120`, `53/53` outputs byte-identical to `bbd80445` `[M]`).

*(For the earlier `v3.0.0` methodology technical report and archived replication dataset, see Zenodo [10.5281/zenodo.25478016](https://doi.org/10.5281/zenodo.25478016) and [10.5281/zenodo.25478041](https://doi.org/10.5281/zenodo.25478041); the numbers on this page reflect the upgraded `v3.1.0` dual-card receipts.)*

---

## 1. Architecture & Mathematical Semantics (`ADR-0009` + `v3.1.0`)

1. **Zero-Atomic Deterministic Reverse Sweep-DAG + Persistent Ready-Queue Backward (`v3.1.0`):** Reverses the exact level-scheduled upwind Gauss–Seidel sweep DAG (`i -> n-1-i`, `l -> L-1-l`). Each grid point pulls cotangents from completed downwind children in canonical order `(2, 3, 6, 7)` using compact FP32 `R_bar` buffers and a post-sweep boundary pull — achieving **zero floating-point atomics** and **bitwise-deterministic GPU gradients** across repeated runs and within-level permutations (`0` bit diffs across `20` repeats/permutations on both `sm_61` and `sm_120` `[M]`). In `v3.1.0`, a **persistent ready-queue backward executor** and **persistent `SwgAdjEngine`** (reusing `gpu::Engine` + `G=1` tables across calls and skipping untaped adjoint allocations) collapse `24,252 -> 483` kernel launches on `haringvliet01` (`50×` fewer; `11,547`–`12,827 -> 387` on `K=15` reefs) and eliminate `71` redundant D2D `post` copies (`27.58 -> 13.98 GB` on `haringvliet01 B=8`, `-49.3%`).
2. **Exact Executed-Thomas Transpose & One-Shot Table Pullback:** Transposes the exact executed Thomas elimination/back-substitution (`SOLMAT`), unrolls Madsen `IBOT=3` (`<= 50`-step quasi-Newton), accumulates sign-invariant refraction planes `(gx, gy)` across all `4K` sweeps, uses 32-bit DIA frequency indices (`40,000` tested in `v3.1.0`), and performs a single final FP64 pullback into `(botlev, wlev, cf, wind, psurf)` with zero per-sweep static depth gathers.
3. **Explicit Dual-Mode Contract & `v3.1.0` Selective Stability-Thresholded Shift (No Silent Mode Fallback):**
   - **`mode="discrete"` (Mode B, default):** Exact finite-$K$ reverse-mode AD of SWAN 41.51's executed iteration (binomial/Revolve checkpointing, full tape, or pinned host-memory spill). **Fail-closed stability gate:** refuses `IQUAD=2` combined with wind (`SWG_ADJ_E_UNSTABLE`) where lagged Patankar–Picard DIA wind-sea damping causes exponential reverse-mode oscillation.
   - **`mode="dia_implicit"` (Mode P, explicit caller opt-in):** Exact algebraic transpose of the diagonally preconditioned defect-correction splitting `(M + D) δx = δr − δM xp + D δold` on active `IQUAD=2` DIA rows (`0` extra VRAM, `0` forward solver edits, bit-identical to `discrete` when `IQUAD=0`). In `v3.1.0`, the shift is **stability-thresholded** at `r = 0.50` (with positive-diagonal guard `M > 0`):
     $$D(r) = \max\!\left(0,\; \frac{\Delta_{\text{raw}} - r\,|M_{ii}|}{1 + r}\right), \qquad r = 0.50.$$
     Every row strictly satisfies local self-amplification $|\mu(D)| \le 0.50 < 1$, while already-contractive rows ($\Delta_{\text{raw}} \le 0.50|M_{ii}|$) receive $D = 0$ (zero bias and skipped shifted-Thomas re-factorization). In CPU FP64 tests (`s1_thresh_shift` on both hosts `[M]`), this reduces compact `komen25 K=10` `TM01` bias **`499×`** (`-2.165% -> +0.0043%` Gaussian; `229×`, `-1.994% -> +0.0087%` uniform) and `westh25 K=15` **`10.4×`** (`-1.488% -> -0.1424%` Gaussian; `5.4×`, `-1.431% -> -0.2673%` uniform) vs `v3.0.0`, keeps `westh25 K=25` strictly stable (`G4 = 1.0021`, `0` non-finite, where `discrete` blows up), passes exact compact duality **`G2 <= 1.96e-15`** (`sm_61` dev host) / **`<= 2.17e-15`** (`sm_120` host), and bypasses **`95.1%–99.3%`** of shifted-Thomas solves on compact decks (and in single-host diagnostic runs, `98.1%` / `85×` fewer on `m1b_roi_surfspot_a` and `~80%` / `6.0×` fewer on `haringvliet01`). On GPU (`thresh_r`, both `sm_61` and `sm_120` `[M]`), `4/4` matched-$K$ pairs (`komen25 K=10/25`, `westh25 K=15/25`) match pristine serial SWAN 41.51 & CPU with `0 / 48,384` forward diffs per case and VJP `L2 <= 1.22e-7` (`cos >= 0.999999999999993`).
   - **`mode="ift"` (Mode A):** Refused fail-closed in release `v3.1.0` (`SWG_ADJ_E_UNSUPPORTED` / `SWG_ADJ_E_CERTIFICATE`) pending per-point/per-column fixed-point certification.
4. **Device FP64 Discipline & Zero Spills:** Uses FP64 accumulators strictly inside `src/adjoint/` for scalar chain rules, own-point parameter/table accumulators, and one-shot table pullbacks (never `[npoint][mdc*msc]` FP64 spectral planes). Native SASS compilation verifies **`0` embedded PTX**, **`0` register spills**, **`0` RPATH/RUNPATH**, and **`0` solve-loop allocations** on both `sm_61` and `sm_120` `[M]`.

---

## 2. Building `libswg_adjoint.so`

In `v3.1.0`, `SWG_BUILD_ADJOINT` defaults to **`ON`** in strict FP32 `Release` CMake builds (`cuda` and `cpu` presets) and is automatically skipped with a status note in `Debug`, `cpu-asan`, or `SWG_REAL64` builds:

```bash
export SWG_CUDA_ARCH=61        # 61 (GTX 1080 Ti) or 120 (RTX 5090)
scripts/build.sh cuda          # builds build/cuda/libswg_adjoint.so (+ libswg_adjoint.so.1)
# Disable explicitly if not needed:
# cmake --preset cuda -DSWG_BUILD_ADJOINT=OFF && cmake --build --preset cuda
```

---

## 3. C99 ABI (`src/adjoint/abi/adj_capi.h`) & Python `AdjointEngine`

### Zero-Dependency C99 ABI (`SWG_ADJ_ABI_VERSION = 1`)

`libswg_adjoint.so` exports **exclusively 13 C symbols** (`src/adjoint/adjoint.map`, `<stddef.h>` and `<stdint.h>` only — zero C++, CUDA, PyTorch, or JAX header dependency):

`swg_adj_abi_version`, `swg_adj_strerror`, `swg_adj_last_error`, `swg_adj_default_config`, `swg_adj_plan`, `swg_adj_create`, `swg_adj_get_bc_nodes`, `swg_adj_forward`, `swg_adj_backward`, `swg_adj_zero_buffer`, `swg_adj_wait`, `swg_adj_release`, `swg_adj_destroy`.

Every public struct carries `struct_size` and `abi_version`. `swg_adj_plan` computes exact device/host memory bytes before allocation; `swg_adj_create` builds a persistent reusable `SwgAdjEngine` (amortizing device arenas and `G=1` tables across calls in `v3.1.0`); `swg_adj_forward` returns an immutable `SwgAdjLease*` consumed by `swg_adj_backward`; and any non-OK return scrubs every validated writable output/gradient buffer to exact zero bytes before returning.

### Python `AdjointEngine` Quickstart (`python/swg_batch/`)

`AdjointEngine` is lazily exported from `swg_batch` (importing `swg_batch` has zero error or dependency when `libswg_adjoint.so` is absent):

```python
import numpy as np
from swg_batch import AdjointEngine

# 1. Inspect exact VRAM & workspace budget BEFORE allocating
plan = AdjointEngine.plan_config(
    mode="dia_implicit",            # explicit: "discrete" or "dia_implicit" (no auto mode)
    backend="cuda",                 # "cuda" or "cpu"
    capsule_path="reef.0001.swgc",  # captured via SWG_CAPSULE=reef swangpu
    batch_size=1,
    n_groups=1,
    max_iterations=15,
    k_mode="forced",
    checkpoint_policy="revolve",    # "full_tape", "revolve", or "host_spill"
    checkpoint_slots=8,
    observables=["HS", "DISSURF"],
    params=["depth", "cf"],
)
assert plan.fits_vram

# 2. Run forward + exact reverse-mode backward pass (zero-copy NumPy or DLPack buffers)
with AdjointEngine(
    mode="dia_implicit",
    backend="cuda",
    capsule_path="reef.0001.swgc",
    batch_size=1,
    n_groups=1,
    max_iterations=15,
    k_mode="forced",
    checkpoint_policy="revolve",
    checkpoint_slots=8,
    observables=["HS", "DISSURF"],
    params=["depth", "cf"],
) as eng:
    outputs, lease, fwd_rcpt = eng.forward({"depth": depth_f32, "cf": cf_f32})
    with lease:
        dL_dHS = 2.0 * (outputs["HS"] - target_hs) / target_hs.size
        grads, bwd_rcpt = eng.backward(lease, {"HS": dL_dHS.astype(np.float32)})
        # grads["depth"] has shape [G, N]; grads["cf"] has shape [G] (or [G, N] when VARFR=1)
```

---

## 4. Supported Scope & Fail-Closed Refusal Matrix (`v3.1.0`)

Differentiable SWAN `v1` operates on stationary `M1-POS` capsules admitted by the forward strict release gate and explicitly refuses every out-of-scope combination:

| Category | Supported in `v3.1.0` (verified card/host noted) | Fail-Closed Refused / Unverified (`[U]`) |
|---|---|---|
| **Adjoint Modes** | `mode="discrete"` (`IQUAD=0` or `IQUAD=2` without wind), `mode="dia_implicit"` (`IQUAD=2` with/without wind, selective shift `r=0.50`; bit-identical to `discrete` on `IQUAD=0`) — verified `sm_61` & `sm_120` `[M]` | `mode="discrete"` on `IQUAD=2 + wind` (`SWG_ADJ_E_UNSTABLE`); `mode="ift"` (`SWG_ADJ_E_UNSUPPORTED` / `E_CERTIFICATE`) |
| **Parameters (`7`)** | `depth` `[G, N]`, `wlev` `[G]`, `cf` `[G]` or `[G, N]` (`IBOT=1/2/3`, `VARFR`), `psurf` `[G, 2]` `(alpha, gamma)`, uniform `wind` `[B, 2]` AND **spatial `wind` `[B, 2, N]` (`VARWI=1`, `SWIND3`/`SWIND5`)**, `bc_spec` `[B, N_bc, msc, mdc]`, `initial_ac2` `[B, N, msc, mdc]` (`ICOND=4`) — all `7` verified on **both `sm_61` & `sm_120` `[M]`** | Prescribed `BGRIDP` nodes in `initial_ac2` have exact `0.0` forward effect and `0.0` gradient (SWAN `SNEXTI` overwrite semantics) |
| **Observables (`10`)** | `HS`, `HS2`, `TM01`, `DIR`, `DSPR`, `QB`, `DISSURF`, `UBOT`, `URMS` (`[B, N_roi]`, `swanout1`-exact), plus full `AC2` (`[B, N, msc, mdc]`) | Argmax observables `RTP`, `PDIR`, `TPS` (`SWG_ADJ_E_NONDIFF`); live singular derivatives (`SWG_ADJ_E_NONDIFF`) |
| **Physics & Grids** | Stationary regular Cartesian `M1-POS` (`BSBT`/`SORDUP`, `GEN3 WESTH`/`KOMEN`, `IQUAD=0/2`, **`ITRIAD=0/1/5` `LTA` & `DCTA`** incl. `B>1, G=1`, `ISURF=0/1`, `IBOT=0..3` + `VARFR`, `VARWI=0/1`, `ICOND=0/4`, `BNAUT`/`ALPC`/`INRHOG`/`RHO` conventions — **both `sm_61` & `sm_120` `[M]`**) | Exact 4-Wave `IQUAD=51–53`, `IQUAD=1/3/8`, nonstationary (`NSTATC=1`), `DYNDEP=1`, `PROPSC=3`, `OPTG=3/5`, `S2` obstacles/diffraction, `prod` FP profile (`SWG_ADJ_E_UNSUPPORTED`) |
| **Checkpointing** | `full_tape`, `revolve` (`c >= 1`), `host_spill` (pinned host memory) | Exceeding `vram_budget_bytes` or `host_budget_bytes` (`SWG_ADJ_E_OOM`) |
| **Framework Adapters** | Zero-copy NumPy & DLPack `Buffer` via `AdjointEngine` (verified `sm_61` + `sm_120` `[M]`) | `swg_batch.torch_op` & `swg_batch.jax_op`: **`FRAMEWORK_VERIFIED = False`** (contract/stub-tested only; live PyTorch/JAX execution `[U]`) |

---

## 5. Verified Dual-Card Performance (`G6`, `v3.1.0`, `sm_61` & `sm_120` `[M]`)

Measured on locked idle GPUs with paired AB/BA untaped vs taped+backward protocols (`10` pairs/case, Revolve `c=8`, `0` register spills, `0` solve-loop allocations, `0` replay diffs; `sm_61` commit `2c18bde5dbda`, `sm_120` commit `785764eb32eb`, zero `src/`/`python/` diff between them):

| Deck (`G=1`, `c=8` Revolve) | Mode & `K` | `B` | `sm_61` C API / Python (Taped Fwd) `[M]` | `sm_120` C API / Python (Taped Fwd) `[M]` | Internal `s2_cuda` (`sm_61` / `sm_120`) | VRAM Plan | Status |
|---|---|---:|---:|---:|---:|---:|---|
| **`m1b_surf`** | `discrete`, `K=15` | `1` | **`3.18×`** / **`3.18×`** (`1.001×`) | **`3.20×`** / **`3.20×`** (`0.995×`) | `3.20×` / `3.18×` | `144.6 MB` | Verified |
| **`m1b_surf`** | `discrete`, `K=15` | `8` | **`2.12×`** / **`2.12×`** (`1.001×`) | **`3.28×`** / **`3.28×`** (`1.000×`) | `2.13×` / `3.42×` | `1,140.3 MB` | Verified |
| **`m1b_roi_surfspot_a`** | `dia_implicit`, `K=15` | `1` | **`3.38×`** / **`3.38×`** (`1.000×`) | **`3.54×`** / **`3.54×`** (`1.002×`) | `3.38×` / `3.55×` | `219.2 MB` | Verified |
| **`m1b_roi_surfspot_a`** | `dia_implicit`, `K=15` | `8` | **`2.31×`** / **`2.31×`** (`1.001×`) | **`3.73×`** / **`3.72×`** (`0.998×`) | `2.32×` / `3.83×` | `1,661.9 MB` | Verified |
| **`haringvliet01`** *(exp.)* | `dia_implicit`, `K=18` | `1` | **`6.07×`** / **`6.07×`** (`1.001×`) | **`6.29×`** / **`6.28×`** (`0.991×`) | `6.10×` / `6.35×` | `426.7 MB` | **Experimental** |
| **`haringvliet01`** *(exp.)* | `dia_implicit`, `K=18` | `8` | **`6.27×`** / **`6.27×`** (`1.003×`) | **`5.93×`** / **`5.92×`** (`1.000×`) | `6.37×` / **`6.76×`** | `3,214.9 MB` | **Experimental** |

<sub>**Honest `G6` harness & denominator disclosure (`v3.1.0`):**
- **GTX 1080 Ti (`sm_61`):** **`6/6` rows PASS (`g6_capi_sm61.json` `passed: true`)**. `haringvliet01 B=8` drops from `7.96×` (`v3.0.0`) to **`6.37×`** `s2_cuda` (`6.27×` C/Py), `m1b_surf B=8` drops `2.70× -> 2.13×` `s2_cuda` (`2.12×` C/Py), `m1b_roi_surfspot_a B=8` drops `2.72× -> 2.32×` `s2_cuda` (`2.31×` C/Py), and all `6` C/Py untaped forwards stay within **`0.999×–1.015×`** of `s2_cuda`.
- **RTX 5090 (`sm_120`):** **All `6/6` rows are now `<= 6.76×` (well below `ADR-0009`'s `8.0×` ceiling!)**. On `haringvliet01 B=8`, reverse wall drops from `4,024.5 ms` (`v3.0.0`) to **`3,214.6 ms`** (`-20.1%`; `8.32× -> 6.76×` `s2_cuda`, `5.93×` C / `5.92×` Py, with C/Py reverse `3,220.3 / 3,221.4 ms`), while persistent `SwgAdjEngine` reuse cuts C untaped forward from `868.2 ms` to **`542.9 ms`** (`-37.5%`), narrowing the C-vs-`s2` untaped gap from `+384.8 ms` to **`+66.7 ms`** against `476.2 ms` `s2_cuda` (eliminating **`82.7%`** of the gap). However, under `v3.1.0`'s tightened `6.5×` reverse / `1.05×` untaped harness gate, **`5/6` rows pass on `sm_120`** while experimental `haringvliet01 B=8` reads `6.76×` (`6.755×`) `s2_cuda` and `1.140×` C untaped (`1.142×` Py), setting top-level **`g6_capi_sm120.json` `passed: false`**. `haringvliet01` remains explicitly classified as **experimental** because hard `PHILIM` clipping non-smoothness is an irreducible limit of unmodified SWAN 41.51 under zero forward edits.</sub>

---

## 6. Blind 2D Reef Bathymetry Inversion — Synthetic Twin Experiment (`G5-lite`, GTX 1080 Ti `sm_61` `[M]`)

To test whether reverse-mode gradients solve inverse seabed problems against unmodified FP32 SWAN 41.51, `G5-lite` runs a **synthetic twin experiment (noise-free SWAN observations, 16-parameter hidden reef; not field data)** on **GTX 1080 Ti (`sm_61` `[M]`, re-verified with `v3.1.0` `r = 0.50` at commit `2c18bde5dbda`; not run on `sm_120` `[U]`)** from `3` fitting wave states plus `1` held-out test state across `3` distinct initial guesses (`baseline_flat`, `shifted_decoy_reef`, `inverted_overdeep`) on both `m1b_surf` (`discrete`) and `m1b_roi_surfspot_a` (`dia_implicit`), comparing adjoint L-BFGS against **equal forward-evaluation** finite differences and an extended 2-step FD baseline (`35–36` forward evaluations). Note that matching forward evaluations does not match wall time on `16` parameters: the adjoint also ran `15–21` backward passes and took `2.26×–3.09×` longer wall time than equal forward-eval FD (`283–384 s` vs `103–170 s` on `N_p=16`), whereas reverse-pass cost is independent of parameter count `[I]`, unlike finite differences:

| Reef Deck (Mode, `sm_61`) | Method | Starts Passed (`>=50%` depth & held-out $H_s$ drop, crest `<=2` cells) | Depth RMSE Drop | Held-Out $H_s$ RMSE Drop | Reef Crest Error | Cold Finalist Bit Diffs vs Serial |
|---|---|---:|---:|---:|---:|---:|
| **`m1b_surf`** (`discrete`) | **Adjoint L-BFGS** (`20–31` fwd / `17–21` bwd; `2.26×–2.57×` FD wall) | **`3 / 3`** | **`93.4%–96.3%`** | **`88.6%–90.5%`** | **`0.0` cells** (`3/3`) | **`0`** (`3/3`) |
| **`m1b_surf`** (`discrete`) | Equal forward-eval FD (`20–31` fwd) | `0 / 3` | `11.9%–29.0%` | `14.3%–22.9%` | `2.2–11.7` cells | — |
| **`m1b_surf`** (`discrete`) | Extended 2-step FD (`35` fwd) | `0 / 3` | `27.0%–45.6%` | `25.4%–32.6%` | `0.0–11.7` cells | — |
| **`m1b_roi_surfspot_a`** (`dia_implicit`, `r=0.50`) | **Adjoint L-BFGS** (`15–17` fwd / `15–16` bwd; `2.97×–3.09×` FD wall) | **`3 / 3`** | **`92.2%–96.3%`** | **`93.5%–96.5%`** | **`0.0` cells** (`3/3`) | **`0`** (`3/3`) |
| **`m1b_roi_surfspot_a`** (`dia_implicit`) | Equal forward-eval FD (`15–17` fwd) | `0 / 3` | `0.5%–1.4%` | `0.4%–1.4%` | `12.8–14.3` cells | — |
| **`m1b_roi_surfspot_a`** (`dia_implicit`) | Extended 2-step FD (`35–36` fwd) | `2 / 3` | `58.0%–66.2%` | `50.8%–76.7%` | `1.0–6.3` cells | — |

---

## 7. Verification Scorecard (`G1–G6`, `B4` & `v3.1.0` Targets `[M]`, Card/Host Scoped)

- **Forward Bit-Identity (`G1`, `sm_61` & `sm_120` `[M]`):** `7+7+2` forward cubins (`libswgcore.a`, `libswg_host.so`, `libswg_batch.so`) 100% bit-identical on both `sm_61` and `sm_120`; `0 / 5,301,504` spectral-bin replay diffs vs pinned serial SWAN 41.51 (`bbd80445`) on `sm_61` and cross-host attested serial (`013bcd2f`, `53/53` outputs byte-identical to `bbd80445`) on `sm_120`.
- **Selective Shift `r = 0.50` (`thresh_shift` CPU FP64 both hosts & `thresh_r` GPU both cards `[M]`):** `s1_thresh_shift` (CPU FP64 on both hosts) verifies `komen25 K=10` `TM01` bias `+0.0043%` Gaussian / `+0.0087%` uniform (`499×` / `229×` vs `v3.0.0`), `westh25 K=15` `-0.1424%` Gaussian / `-0.2673%` uniform (`10.4×` / `5.4×`), `westh25 K=25` stability (`G4 = 1.0021`), `G2 <= 1.96e-15` (`sm_61` dev host) / `<= 2.17e-15` (`sm_120` host), `95.1%–99.3%` shifted-Thomas bypass, `0` non-finite, and 32-bit frequency IDs (`40,000` tested). On **both `sm_61` and `sm_120` GPUs**, `thresh_r` verifies `4/4` matched-$K$ pairs (`0 / 48,384` forward diffs vs pristine serial SWAN 41.51 & CPU, `L2 <= 1.22e-7`, `cos >= 0.999999999999993`).
- **`VARWI=1` GPU & `ITRIAD=1` `LTA` (`target3`, `sm_61` & `sm_120` `[M]`):** `9/9` combinations (`lta`, `varwi_komen` `dia_implicit`, `varwi_westh` `discrete`, across `B=1/4, G=1/4`) plus `ITRIAD=0` negative control (`24,007` AC2 bit diffs, `91.2%` depth-grad diff) pass natively on **both `sm_61` and `sm_120`**: `0 / 48,384` case-0 oracle diffs, `0` batch CPU/GPU diffs (`48,384` / `193,536`), `max VJP L2 = 1.811e-7` (`cos >= 0.999999999999984`), and real FP32 FD (`B=1, G=1`): `lta` depth `0.00115%`, `varwi_komen` wind `0.044%` (`0.04403%`), `varwi_westh` wind `0.134%` (`0.13437%`).
- **Derivative Anchors (`G3a`, CPU FP64 dev host `[M]`) & Conventions (`sm_61` & `sm_120` `[M]`):** `44/44` derivative blocks (`352` pairs) pass **CPU FP64 (dev host)** dot-product (`<= 10⁻¹⁰` visit / `<= 10⁻⁸` sweep) and Taylor-decay checks (`build/cpu/s1_derivatives`); rotated/nautical/energy conventions (`ALPC=15°`, `BNAUT=1`, `DNORTH=101°`, `INRHOG=1`, `RHO=1030`) verified on **both `sm_61` and `sm_120`** (`0 / 48,384` forward diffs, `0 / 5,376` mixed BC diffs, FP64 `cos >= 0.9999999999999`).
- **Real FP32 Finite-Difference Matrix (`B4`, BOTH `sm_61` & `sm_120` `[M]`):** Under the amended `32-ULP` well-conditioned selector, **`43 PASS / 63 UNSCORED / 0 FAIL`** on **both cards** with max relative error **`1.613%`** (`warm` `initial_ac2 → QB`); `fetch K=2 HS` wind has **`2 PASS`** (`0.160%` north / `0.607%` east) + `1 UNSCORED` (`gen3_wind`), while non-fetch multi-iteration `wind` (`K>1`) stays unscored under FP32 FD. *(Historical pre-polish disclosure: under the earlier step selector, `47/48` passed of `103` candidate pairs with one `7.70%` FP32 step-cancellation outlier on `warm` `initial_ac2 → DISSURF` against the `5%` band, while FP64 tangent and anchored checks agreed to `10⁻⁸`.)*
- **Determinism, Reuse, Sanitizers & Contract Suite (`G2`/`G4`, `sm_61` & `sm_120` `[M]`):** `20` repeated/permuted GPU backwards (`discrete` & `dia_implicit`) produce **`0` bit diffs** (`cos=1.0`, `L2=0.0`) on both `sm_61` and `sm_120`; **`6/6` persistent-engine reuse/mutation contracts** PASS on both cards; **`6/6` `compute-sanitizer`** runs (`memcheck`/`racecheck`/`initcheck`, resident + host-spill) report `0` errors/warnings/hazards on both cards; **`pybridge`** CPU contract suite passes **`130/130`** tests + **`130/130` UBSan** + **`12/12` compiled red mutants killed** (`c99_cpp17_layout_identical = true`) on both hosts.
