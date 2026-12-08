# ADR-0002 — Kernel review 1 (GPT-Astra + Gemini-Neon): adjudication and binding amendments (design v1.3)

Status: **accepted** 2026-12-05 (manager; owner-ordered review, ledger L0030/L0031).
Inputs: `docs/consortium/kernel_review1_astra.md` (A), `kernel_review1_neon.md` (N). Both verdicts: **yes, with
changes** — keep native AOT CUDA, the Fortran front end, serial read versions and the bitwise lockstep.
`docs/KERNEL_DESIGN.md` v1.2 + this ADR = **v1.3**. Labels as in the reviews ([M] measured by the reviewer).

## 1. Adjudication (every top finding)

| # | Finding (source) | Decision | Goes to |
|---|---|---|---|
| 1 | Two live handles: `advance(A)` returns B's spectrum, 3.9 M of 5.95 M AC2 words wrong [M] (A1, N9b) — process-global session singleton | **Accept, merge blocker.** State bound to the handle; until per-handle solves exist a second live solve is refused (`SWG_BUSY`), with A/B, interleaved and A1→A2 tests | m1a-transport fix round |
| 2 | Environment variables can admit unvalidated rows, perturb coefficients, skip the schedule proof in the same binary (A2) | **Accept.** Release target has none of them; a separate validation target links the same production objects plus the hooks | m1a-transport fix round |
| 3 | Bin view with run-time `int64` strides costs 11–14 % [M] (N2); the critic asked for views instead of raw pointer arithmetic | **Accept both:** layout is a compile-time policy (`DirFast`/`FreqFast`), 32-bit offsets inside a spectrum | m1a-transport fix round |
| 4 | Missing barrier after the lead thread writes `HS/UBOT/TMBOT` in SINTGRL (N9a); incomplete topological order silently falls back to level order (A5) | **Accept** (latent race / false test) | m1a-transport fix round |
| 5 | ABI checks element counts, not shapes: swapped 36×32 axes pass [M] (A7) | **Accept.** Rank, ordered extents, kind, column mapping checked on both sides | m1a-transport fix round |
| 6 | Point kernel keeps its whole workspace in global memory, stores 75 % off-sector identities, 64 serial divides on one thread, one warp for 32 Thomas chains. N: sector-compact frequency-fast shared tile + parallel terms = **2.00× (14.13 → 7.06 ms B=1), bits identical [M]**. A: shape specialization 6–9 % [M], *whole* workspace in shared memory **loses** [M], off-sector suppression alone ≈ 1–4 % [M] | **Accept as measured candidates** (the two measurements are different variants, not a contradiction): §2 below, lane `m1a-perf`, selection by §4.5 on the real kernel with the bitwise gate. Target ≤ 7 ms/iteration B=1 transport | new lane m1a-perf |
| 7 | Two executors (`CudaBackend` probe-only, `CudaTExec` transport-only); EXEC decided on a synthetic probe (A6, N3) | **Accept.** One executor template over the point function; EXEC re-measured on real kernels; §3 below amends the rule | m1a-perf |
| 8 | Tables rebuilt before the reuse test (17.9 ms/solve [M]; ≈ 2.8 s at 10⁶ points [I]); AC2 materialised after every hosted solve (A8, N5) | **Accept.** Key by input epoch first; sync only what the next consumer reads; conflict derivation off the production path of proven structured schedules | m1a-perf (epoch cache), M1b (lazy sync) |
| 9 | Host Fortran rebuilt on every core relink; build-machine RPATHs; no relocatable package (A9, N4) | **Accept.** Incremental dev build; installable relocatable runtime with zero client compiles is an **M1 requirement**; S1 also scored at the installed command | manager / infra lane |
| 10 | Math lane: N — do not ship glibc-emulating FP64 math, use native FP32 + tolerances; A — pin the real call sites, price strict math on the hot sites, honest claims | **Decide by measurement**, §4 below. Neither "strict everywhere" nor "native everywhere" is adopted by argument | lane m1b-math (re-scoped) |
| 11 | DCTA: third candidate between full `QTRI2` and regeneration (cached `FT⁴` per active pair, `K^P` per frequency; 3,968 → 1,820 B/slot [I]) (A4) | **Accept as candidate** of measurement TRIAD | M1b triad lane |
| 12 | Host floor of the Canairy chain unknown; 24 processes, text nest hand-off (N10, A §3) | **Accept.** CANAIRY-FLOOR is measured now; if the host floor > 3 s, serve mode + binary nest hand-off + device output integrals move from M6 into M1b/M2 (design §5 already allows it) | manager measurement, then ADR |
| 13 | D1 in the field: installed replay command, ordered chunk hashes, event-flip diff, capsule on failure (A10, N §5) | **Accept**, before M1b admits a second slice | m1b debug lane |
| 14 | Gates of 27–84 min rebuild everything (N §7, A §7) | **Accept.** Each lane gate gets a fast incremental mode (attested oracle reused) for the author loop; the clean-room mode stays the merge gate | all lanes |
| 15 | Register/spill cliff when ten routines share one kernel; `strict` and `prod` targets (N8) | **Accept the measurement** (registers, spills, shared bytes reported by every physics lane; `__launch_bounds__`); a `prod` target exists only if §4 decides for it | m1a-perf, M1b |
| 16 | Moments kernel one thread per point; three device syncs per iteration; `TTask` 68 B; slots = width × B (N7, N8) | **Accept as candidates** (bitwise order kept) | m1a-perf |
| 17 | `swpsel_zero` refusal sends axis-aligned grids to the CPU path (N §4) | **Accept**: cliff fixture, then admit | M1b |
| 18 | Unstructured single case is width-starved under exact order (N E4) | **Noted.** Exact order stays the reference; P-targets for unstructured are batch targets; any relaxed order is a post-M3 ADR, opt-in, never default | M3 |
| 19 | Rejected / corrected: "FP64 math is 10–64× slower and cripples the kernel" is [I], not measured; at Haringvliet the kernel is launch/latency-bound (≈ 1 dynamic call per thread per level [I]) → §4 measures it. "Exhaustive 2³² proofs cost weeks": one unary binary32 function is ≈ 10² CPU-seconds [I] → kept | — | — |

## 2. Point-kernel template (amends design §4.3, §4.4) — fixed *before* M1b ports physics on top
- One `Executor<PointFn>` for levels / graph / queue; one point function = named SWAN phases in
  `src/phys/<routine>.h`, each with declared inputs, outputs, scratch lifetime and barrier duty, operating on a
  typed `PointWorkspace` (sector-compact, phase-overlaid, shared memory when it fits the 99 KiB cap, global
  slot fallback otherwise). The same phase code runs in production, cpu-serial and replay; a
  spill-to-slot hook keeps phase inspection lossless.
- Candidates are admitted only bitwise-equal (V2 lockstep + V3) and by the §4.5 rule on an idle GPU.

## 3. Selection rule (amends design §4.5)
Decisions are taken on **real kernels of the admitted slices**, not on a synthetic cost model; a pre-declared
dispatcher that picks an executor by option regime counts as one implementation. Unchanged: ≥ 10 interleaved
paired runs, ≥ 5 % gain at B=1 or B=8, no > 2 % regression on any real profile, setup charged, F1/D1/S1/R1
eligible. M1A_EXEC's "reference stays" remains provisional until re-measured this way.

## 4. Math policy (amends design §2 NUMERIC, replaces the draft m1b-math objective)
1. **Pin** the oracle's math: symbol versions, resolved IFUNC variants, rounding state, compiler folding,
   integer powers, DOUBLE sites — per ported routine. [M: variants differ with CPU flags; hotfile unchanged (A)]
2. **Frozen math stays on the host:** every transcendental whose arguments are epoch-invariant (dispersion
   tables such as `KSCIP1` — 56.65 M of 87.73 M `sinhf` calls [M, A] — `FAC3WW` factors, spectral-grid and
   forcing-epoch constants) is evaluated once by the *same* host libm and uploaded as a table: bit-identical
   by construction, zero device cost.
3. **Dynamic math** (arguments from the live spectrum: `SWCAP` `powf/tanhf` ≈ 2.5 M calls/iteration [M, A],
   Westhuysen, breaking, triads): for each function a strict device implementation (the oracle's algorithm,
   incl. its DOUBLE intermediates) and the native CUDA one are measured on recorded arguments — cost per level
   and bit-mismatch rate.
4. **Decision rule (pre-registered):** if strict dynamic math costs ≤ 4.5 ms per Haringvliet iteration at B=1
   (10 % of P1) and fits P2, strict is the production path and M1b stays **bitwise** against the oracle.
   Otherwise a `prod` target with native math is qualified by pre-registered per-observable tolerances
   (design §6) plus forced-18/free-stop; `strict` stays the validation and bisect build. Claims: exhaustive
   over 2³² only for unary binary32; recorded + stress domains for bivariate/DOUBLE, stated as such.

## 5. Milestone changes
M1 additionally requires: handle isolation (#1), relocatable runtime (#9), a batch of 8 *different* forcings
(not scaled copies) for P2, and the full 12 × (parent → nest) Canairy chain for P4. Order of work:
transport fix round → merge → `m1a-perf` (template, §2) → `m1b-math` step 1–3 and one vertical physics slice
(source term → matrix → strict math → output) → remaining Haringvliet/Canairy physics.
