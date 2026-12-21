# Differentiable SWAN (`libswg_adjoint.so` / `AdjointEngine`)

**SWAN_GPU `v3.0.0`** ships a GPU-native reverse-mode automatic differentiation (adjoint) library (**`libswg_adjoint.so`**, `SONAME=libswg_adjoint.so.1`, exact `13` `swg_adj_*` C99 ABI exports) and zero-copy Python/DLPack wrapper (**`swg_batch.AdjointEngine`**) implementing [ADR-0009](https://github.com/science-to-gpu/swan_gpu/blob/main/docs/adr/ADR-0009-differentiable-swan.md).

It computes exact gradients (`loss.backward()`-style sensitivities) through the stationary full-physics spectral SWAN solver (`M1-POS`) while leaving every forward solver binary and cubin 100% untouched (**`7+7+2` forward cubins bit-identical** in `libswgcore.a`, `libswg_host.so`, and `libswg_batch.so` on both `sm_61` and `sm_120`; **`0 / 5,301,504` spectral-bin replay diffs** vs pinned serial SWAN 41.51 `bbd80445` on `sm_61` and cross-host attested `013bcd2f` on `sm_120`, `53/53` outputs byte-identical to `bbd80445` `[M]`).

---

## 1. Architecture & Mathematical Semantics (`ADR-0009`)

1. **Zero-Atomic Deterministic Reverse Sweep-DAG:** Reverses the exact level-scheduled upwind Gauss–Seidel sweep DAG (`i -> n-1-i`, `l -> L-1-l`). Each grid point pulls cotangents from completed downwind children in canonical order `(2, 3, 6, 7)` using compact FP32 `R_bar` buffers and a post-sweep boundary pull — achieving **zero floating-point atomics** and **bitwise-deterministic GPU gradients** across repeated runs and within-level permutations (`0` bit diffs across `20` repeats/permutations on both `sm_61` and `sm_120` `[M]`).
2. **Exact Executed-Thomas Transpose & One-Shot Table Pullback:** Transposes the exact executed Thomas elimination/back-substitution (`SOLMAT`), unrolls Madsen `IBOT=3` (`<= 50`-step quasi-Newton), accumulates sign-invariant refraction planes `(gx, gy)` across all `4K` sweeps, and performs a single final FP64 pullback into `(botlev, wlev, cf, wind, psurf)` with zero per-sweep static depth gathers.
3. **Explicit Dual-Mode Contract (No Silent Mode Fallback):**
   - **`mode="discrete"` (Mode B, default):** Exact finite-$K$ reverse-mode AD of SWAN 41.51's executed iteration (binomial/Revolve checkpointing, full tape, or pinned host-memory spill). **Fail-closed stability gate:** refuses `IQUAD=2` combined with wind (`SWG_ADJ_E_UNSTABLE`) where lagged Patankar–Picard DIA wind-sea damping causes exponential reverse-mode oscillation.
   - **`mode="dia_implicit"` (Mode P, explicit caller opt-in):** Exact algebraic transpose of the diagonally preconditioned defect-correction splitting `(M + Δ) δx = δr − δM xp + Δ δold` on active `IQUAD=2` DIA rows (`Δ` recomputed bit-identically from `z.old`: `0` extra VRAM, `0` forward solver edits, bit-identical to `discrete` when `IQUAD=0`).
   - **`mode="ift"` (Mode A):** Refused fail-closed in release `v3.0.0` (`SWG_ADJ_E_UNSUPPORTED` / `SWG_ADJ_E_CERTIFICATE`) pending per-point/per-column fixed-point certification.
4. **Device FP64 Discipline & Zero Spills:** Uses FP64 accumulators strictly inside `src/adjoint/` for scalar chain rules, own-point parameter/table accumulators, and one-shot table pullbacks (never `[npoint][mdc*msc]` FP64 spectral planes). Native SASS compilation verifies **`0` embedded PTX**, **`0` register spills**, **`0` RPATH/RUNPATH**, and **`0` solve-loop allocations** on both `sm_61` and `sm_120` `[M]`.

---

## 2. Building `libswg_adjoint.so`

In `v3.0.0`, `SWG_BUILD_ADJOINT` defaults to **`ON`** in strict FP32 `Release` CMake builds (`cuda` and `cpu` presets) and is automatically skipped with a status note in `Debug`, `cpu-asan`, or `SWG_REAL64` builds:

```bash
export SWG_CUDA_ARCH=61        # 61 (GTX 1080 Ti) or 120 (RTX 5090)
scripts/build.sh cuda          # builds build/cuda/libswg_adjoint.so (+ libswg_adjoint.so.1)
# Disable explicitly if not needed:
# cmake --preset cuda -DSWG_BUILD_ADJOINT=OFF
```

---

## 3. C99 ABI (`src/adjoint/abi/adj_capi.h`) & Python `AdjointEngine`

### Zero-Dependency C99 ABI (`SWG_ADJ_ABI_VERSION = 1`)

`libswg_adjoint.so` exports **exclusively 13 C symbols** (`src/adjoint/adjoint.map`, `<stddef.h>` and `<stdint.h>` only — zero C++, CUDA, PyTorch, or JAX header dependency):

`swg_adj_abi_version`, `swg_adj_strerror`, `swg_adj_last_error`, `swg_adj_default_config`, `swg_adj_plan`, `swg_adj_create`, `swg_adj_get_bc_nodes`, `swg_adj_forward`, `swg_adj_backward`, `swg_adj_zero_buffer`, `swg_adj_wait`, `swg_adj_release`, `swg_adj_destroy`.

Every public struct carries `struct_size` and `abi_version`. `swg_adj_plan` computes exact device/host memory bytes before allocation; `swg_adj_forward` returns an immutable `SwgAdjLease*` consumed by `swg_adj_backward`; and any non-OK return scrubs every validated writable output/gradient buffer to exact zero bytes before returning.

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

## 4. Supported Scope & Fail-Closed Refusal Matrix (`v3.0.0`)

Differentiable SWAN `v1` operates on stationary `M1-POS` capsules admitted by the forward strict release gate and explicitly refuses every out-of-scope combination:

| Category | Supported in `v3.0.0` (verified card/host noted) | Fail-Closed Refused / Unverified (`[U]`) |
|---|---|---|
| **Adjoint Modes** | `mode="discrete"` (`IQUAD=0` or `IQUAD=2` without wind), `mode="dia_implicit"` (`IQUAD=2` with/without wind; bit-identical to `discrete` on `IQUAD=0`) — verified `sm_61` & `sm_120` `[M]` | `mode="discrete"` on `IQUAD=2 + wind` (`SWG_ADJ_E_UNSTABLE`); `mode="ift"` (`SWG_ADJ_E_UNSUPPORTED` / `E_CERTIFICATE`) |
| **Parameters (`7`)** | `depth` `[G, N]`, `wlev` `[G]`, `cf` `[G]` or `[G, N]` (`IBOT=1/2/3`, `VARFR`), `psurf` `[G, 2]` `(alpha, gamma)`, uniform `wind` `[B, 2]` (`SWIND3`/`SWIND5`), `bc_spec` `[B, N_bc, msc, mdc]`, `initial_ac2` `[B, N, msc, mdc]` (`ICOND=4`) | Spatial `wind` `[B, 2, N]` (`VARWI`): contract-tested on CPU in `pybridge`, **`[U]`** on GPU (all GPU receipt plans had `varwi=false`); prescribed `BGRIDP` nodes in `initial_ac2` have exact `0.0` forward effect and `0.0` gradient (SWAN `SNEXTI` overwrite semantics) |
| **Observables (`10`)** | `HS`, `HS2`, `TM01`, `DIR`, `DSPR`, `QB`, `DISSURF`, `UBOT`, `URMS` (`[B, N_roi]`, `swanout1`-exact), plus full `AC2` (`[B, N, msc, mdc]`) | Argmax observables `RTP`, `PDIR`, `TPS` (`SWG_ADJ_E_NONDIFF`); live singular derivatives (`SWG_ADJ_E_NONDIFF`) |
| **Physics & Grids** | Stationary regular Cartesian `M1-POS` (`BSBT`/`SORDUP`, `GEN3 WESTH`/`KOMEN`, `IQUAD=0/2`, `ITRIAD=0/5` `DCTA`, `ISURF=0/1`, `IBOT=0..3` + `VARFR`, `ICOND=0/4`, `BNAUT`/`ALPC`/`INRHOG`/`RHO` conventions — `sm_61` & `sm_120` `[M]`) | `ITRIAD=1` (`LTA`) GPU adjoint: `sm_61` engine-only receipt `[M]`, **`[U]`** on `sm_120`; Exact 4-Wave `IQUAD=51–53`, `IQUAD=1/3/8`, nonstationary (`NSTATC=1`), `DYNDEP=1`, `PROPSC=3`, `OPTG=3/5`, `S2` obstacles/diffraction, `prod` FP profile (`SWG_ADJ_E_UNSUPPORTED`) |
| **Checkpointing** | `full_tape`, `revolve` (`c >= 1`), `host_spill` (pinned host memory) | Exceeding `vram_budget_bytes` or `host_budget_bytes` (`SWG_ADJ_E_OOM`) |
| **Framework Adapters** | Zero-copy NumPy & DLPack `Buffer` via `AdjointEngine` (verified `sm_61` + `sm_120` `[M]`) | `swg_batch.torch_op` & `swg_batch.jax_op`: **`FRAMEWORK_VERIFIED = False`** (contract/stub-tested only; live PyTorch/JAX execution `[U]`) |

---

## 5. Verified Dual-Card Performance (`G6`, `sm_61` & `sm_120` `[M]`)

Measured on locked idle GPUs with paired AB/BA untaped vs taped+backward protocols (`10` pairs/case, Revolve `c=8`, `0` register spills, `0` solve-loop allocations; `sm_61` commit `645ee039cb63`, `sm_120` commit `8942ad78cb5b`):

| Deck (`G=1`, `c=8` Revolve) | Mode & `K` | `B` | `sm_61` C API / Python (Taped Fwd) `[M]` | `sm_120` C API / Python (Taped Fwd) `[M]` | Internal `s2_cuda` (`sm_61` / `sm_120`) | VRAM Plan | Status |
|---|---|---:|---:|---:|---:|---:|---|
| **`m1b_surf`** | `discrete`, `K=15` | `1` | **`3.27×`** / **`3.27×`** (`1.001×`) | **`3.31×`** / **`3.31×`** (`1.001×`) | `3.27×` / `3.36×` | `144.3 MB` | Verified |
| **`m1b_surf`** | `discrete`, `K=15` | `8` | **`2.62×`** / **`2.62×`** (`1.001×`) | **`3.39×`** / **`3.39×`** (`1.001×`) | `2.70×` / `3.75×` | `1,139.8 MB` | Verified |
| **`m1b_roi_surfspot_a`** | `dia_implicit`, `K=15` | `1` | **`3.44×`** / **`3.44×`** (`1.000×`) | **`3.72×`** / **`3.72×`** (`0.999×`) | `3.49×` / `3.81×` | `218.7 MB` | Verified |
| **`m1b_roi_surfspot_a`** | `dia_implicit`, `K=15` | `8` | **`2.63×`** / **`2.63×`** (`1.000×`) | **`3.65×`** / **`3.65×`** (`1.000×`) | `2.72×` / `4.32×` | `1,661.2 MB` | Verified |
| **`haringvliet01`** *(exp.)* | `dia_implicit`, `K=18` | `1` | **`6.44×`** / **`6.44×`** (`0.998×`) | **`6.89×`** / **`6.88×`** (`0.997×`) | `6.98×` / `7.61×` | `425.7 MB` | **Experimental** |
| **`haringvliet01`** *(exp.)* | `dia_implicit`, `K=18` | `8` | **`6.46×`** / **`6.46×`** (`1.002×`) | **`4.64×`** / **`4.64×`** (`1.000×`) | `7.96×` / **`8.32×`** | `3,213.4 MB` | **Experimental** |

<sub>Honest denominator disclosure: on RTX 5090 (`sm_120`) `B=8` `haringvliet01`, the reverse pass takes virtually the **same `4.03 s`** through every interface (`4,024.5 ms` `s2_cuda`, `4,027.4 ms` C API, `4,027.7 ms` Python); the C API and Python ratios (`4.64×`) are lower than `s2_cuda` (`8.32×`) strictly because their untaped forward denominator takes `868.2 ms` (`868.4 ms` Py) versus `483.4 ms` (`s2_cuda`), not because the gradient is cheaper. The same forward-call denominator difference puts the `sm_120` coastal-reef internal engine ratio (`s2_cuda`) up to `4.32×` (`m1b_roi_surfspot_a B=8`: `4,094.0 / 947.4 ms` vs C API `4,095.9 / 1,120.8 ms = 3.65×`), above the `3.31×–3.72×` C/Py headline. Because `haringvliet01` internal `s2_cuda` exceeds `8.0×` at `B=8` on `sm_120` (`8.32×`, causing top-level `g6_capi_sm120.json` `passed: false` while all 6 C/Py rows pass `<= 8×`) and exhibits `PHILIM` kink-band sensitivity in `dia_implicit` mode, `haringvliet01` is explicitly classified as **experimental**.</sub>

---

## 6. Blind 2D Reef Bathymetry Inversion — Synthetic Twin Experiment (`G5-lite`, GTX 1080 Ti `sm_61` `[M]`)

To test whether reverse-mode gradients solve inverse seabed problems against unmodified FP32 SWAN 41.51, `G5-lite` runs a **synthetic twin experiment (noise-free SWAN observations, 16-parameter hidden reef; not field data)** on **GTX 1080 Ti (`sm_61` `[M]`; not run on `sm_120` `[U]`)** from `3` fitting wave states plus `1` held-out test state across `3` distinct initial guesses (`baseline_flat`, `shifted_decoy_reef`, `inverted_overdeep`) on both `m1b_surf` (`discrete`) and `m1b_roi_surfspot_a` (`dia_implicit`), comparing adjoint L-BFGS against **equal forward-evaluation** finite differences and an extended 2-step FD baseline (`35–36` forward evaluations). Note that matching forward evaluations does not match wall time on `16` parameters: the adjoint also ran `15–21` backward passes and took `2.25×–3.14×` longer wall time than equal forward-eval FD (`289–384 s` vs `104–171 s` on `N_p=16`), whereas reverse-pass cost is independent of parameter count `[I]`, unlike finite differences:

| Reef Deck (Mode, `sm_61`) | Method | Starts Passed (`>=50%` depth & held-out $H_s$ drop, crest `<=2` cells) | Depth RMSE Drop | Held-Out $H_s$ RMSE Drop | Reef Crest Error | Cold Finalist Bit Diffs vs Serial |
|---|---|---:|---:|---:|---:|---:|
| **`m1b_surf`** (`discrete`) | **Adjoint L-BFGS** (`20–31` fwd / `17–21` bwd; `2.25×–2.59×` FD wall) | **`3 / 3`** | **`93.4%–96.3%`** | **`88.6%–90.5%`** | **`0.0` cells** (`3/3`) | **`0`** (`3/3`) |
| **`m1b_surf`** (`discrete`) | Equal forward-eval FD (`20–31` fwd) | `0 / 3` | `11.9%–29.0%` | `14.3%–22.9%` | `2.2–11.7` cells | — |
| **`m1b_surf`** (`discrete`) | Extended 2-step FD (`35` fwd) | `0 / 3` | `27.0%–45.6%` | `25.4%–32.6%` | `0.0–11.7` cells | — |
| **`m1b_roi_surfspot_a`** (`dia_implicit`) | **Adjoint L-BFGS** (`15–17` fwd / `15–16` bwd; `2.99×–3.14×` FD wall) | **`3 / 3`** | **`92.3%–96.2%`** | **`93.5%–96.4%`** | **`0.0` cells** (`3/3`) | **`0`** (`3/3`) |
| **`m1b_roi_surfspot_a`** (`dia_implicit`) | Equal forward-eval FD (`15–17` fwd) | `0 / 3` | `0.5%–1.4%` | `0.4%–1.4%` | `12.8–14.3` cells | — |
| **`m1b_roi_surfspot_a`** (`dia_implicit`) | Extended 2-step FD (`35–36` fwd) | `2 / 3` | `58.0%–66.2%` | `50.8%–76.7%` | `1.0–6.3` cells | — |

---

## 7. Verification Scorecard (`G1–G6` & `B4` `[M]`, Card/Host Scoped)

- **Forward Bit-Identity (`G1`, `sm_61` & `sm_120` `[M]`):** `7+7+2` forward cubins (`libswgcore.a`, `libswg_host.so`, `libswg_batch.so`) 100% bit-identical on both `sm_61` and `sm_120`; `0 / 5,301,504` spectral-bin replay diffs vs pinned serial SWAN 41.51 (`bbd80445`) on `sm_61` and cross-host attested serial (`013bcd2f`, `53/53` outputs byte-identical to `bbd80445`) on `sm_120`.
- **Derivative Anchors (`G3a`, CPU FP64 dev host `[M]`) & Conventions (`sm_61` & `sm_120` `[M]`):** `44/44` derivative blocks (`352` pairs) pass **CPU FP64 (dev host)** dot-product (`<= 10⁻¹⁰` visit / `<= 10⁻⁸` sweep) and Taylor-decay checks (`build/cpu/s1_derivatives`); rotated/nautical/energy conventions (`ALPC=15°`, `BNAUT=1`, `DNORTH=101°`, `INRHOG=1`, `RHO=1030`) verified on **both `sm_61` and `sm_120`** (`0 / 48,384` forward diffs, `0 / 5,376` mixed BC diffs, FP64 `cos >= 0.9999999999999`).
- **Real FP32 Finite-Difference Matrix (`B4`, GTX 1080 Ti `sm_61` `[M]`; `sm_120` `[U]`):** Under the amended `32-ULP` well-conditioned selector, **`43 PASS / 63 UNSCORED / 0 FAIL`** with max relative error **`1.613%`** (`warm` `initial_ac2 → QB`); `fetch K=2 HS` wind has **`2 PASS`** (`0.160%` north / `0.607%` east) + `1 UNSCORED` (`gen3_wind`), while non-fetch multi-iteration `wind` (`K>1`) stays unscored under FP32 FD. *(Historical pre-polish disclosure: under the earlier step selector, `47/48` passed of `103` candidate pairs with one `7.70%` FP32 step-cancellation outlier on `warm` `initial_ac2 → DISSURF` against the `5%` band, while FP64 tangent and anchored checks agreed to `10⁻⁸`.)*
- **Determinism, Sanitizers & Contract Suite (`G2`/`G4`, `sm_61` & `sm_120` `[M]`):** `20` repeated/permuted GPU backwards (`discrete` & `dia_implicit`) produce **`0` bit diffs** (`cos=1.0`, `L2=0.0`) on both `sm_61` and `sm_120`; **`6/6` `compute-sanitizer`** runs (`memcheck`/`racecheck`/`initcheck`, resident + host-spill) report `0` errors/hazards on both cards; **`pybridge`** contract suite passes **`130/130`** tests + **`130/130` UBSan** + **`12/12` compiled red mutants killed** (`c99_cpp17_layout_identical = true`) on both hosts.
