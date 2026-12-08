# SWAN_GPU — kernel design v1.6 (2026-12-05) = v1.2 text + `ADR-0002` + `ADR-0003` + `ADR-0004` + `ADR-0005`

**Binding amendments (newer ADR wins):**
- `docs/adr/ADR-0002-kernel-review1.md` amends §2 (math policy), §4.3/§4.4 (point-kernel template), §4.5 (selection on real kernels), §5 (M1 requirements).
- `docs/adr/ADR-0003-dev-host-roofline-gates.md` amends §0 (dev-host quantification + roofline gates; S1 native target arch) and adds portability rules.
- `docs/adr/ADR-0004-roofline-fp-and-host-fixes.md` amends ADR-0003 §2 (diagnostic horizon `H` vs reachability-certified architectural bound `(L, U)`), corrects launch diagnosis, enables parallel `strict` + `prod` AOT FP profiles from Day 1, prioritizes `sm_61` 48 KiB / `sm_120` 99 KiB memory efficiency, and specifies `ALLOCATED(XYTST)` + `m0-floor` + build velocity.
- `docs/adr/ADR-0005-inverse-batch-pipeline.md` embeds the owner's core downstream requirement — **fast video-driven reverse-terrain & parameter optimization** (VRAM-limited batches via checked `active_cases[]` and `G=1` direct view in `m1a-perf`; post-`M1-POS` `m2-inverse` lane for `G>1` effective-depth/parameter groups, GPU `update_bathymetry()`, persistent `swg_batch_*` C ABI, `ICOND=4` warm starts, and `swanout1`-exact VRAM ROI extraction).

Binding architecture. Agreed by the consortium Fable / GPT-Astra / Gemini-Neon (record:
`docs/consortium/RESOLUTION.md`, rounds 1–4). Changes need an ADR + manager + ledger DECISION.
Rule of this version: **semantics are decided now; layout, executor and kernel-profile choices are decided
by named M0/M1a measurements with a pre-registered criterion (§4.5), never by argument.**
Labels: [M] measured, [S] read in SWAN source, [I] inferred, [U] unknown.

## 0. Mission and gates

A GPU port of SWAN 41.51 (TU Delft, GPL-3-or-later) that is brutally fast, memory-lean, starts fast, is
feature complete, and never returns a physically wrong answer. Pristine **serial** SWAN 41.51 is the oracle.

| id | gate | committed | stretch |
|---|---|---|---|
| F1 | Fidelity vs serial oracle on every validated path, per-observable pre-registered tolerances (§6) | required | |
| F2 | Feature matrix (§5) 100 % GPU-validated; until then unsupported input **runs the embedded CPU solver or aborts**, never silently differs; fallbacks are counted and reported | required | |
| P1 | Single case Haringvliet (99×89, 5,165 active slots, 36×32 bins; serial oracle 0.90 s/iteration [M]) | ≥ 20× (≤ 45 ms/it) | ≥ 50× |
| P2 | Batch throughput, ≥ 8 independent same-size cases in one process, per-case cost vs serial oracle | ≥ 150× | ≥ 400× |
| P3 | Large grid (≥ 10⁶ active points, 36×32 bins) vs serial oracle | ≥ 100× | ≥ 250× |
| P4 | Canairy operational set (parent 291×195 + nest 315×246, 12 time points, incl. nest I/O chain and all outputs; CPU 16-rank MPI 145 s [M]) | ≤ 15 s | ≤ 5 s |
| S1 | Fresh process → first *executing* sweep (driver/module load, schedule, allocation, upload, first touch; native `sm_120` code, `CUDA_DISABLE_PTX_JIT=1`, empty caches). Reported separately: input parsing, process → valid output, warm-service latency | ≤ 0.5 s | ≤ 0.25 s |
| R1 | Peak VRAM ≤ published **per-option budget** (§4.4); baseline option set (stationary, DIA IQUAD=2, no cached full-size memories): ≤ 1.5 × N_active × MDC × MSC × 4 B + 300 MiB; zero allocations inside the solve; admission test before the solve | required | ≤ 1.25× |
| D1 | Any oracle-vs-GPU divergence is localised to (time step, iteration, sweep, serial rank, phase, bin) by a tool (§7) | required | |

P/S/R numbers are estimates [I] until M1a measures the execution model; they are measured at **every**
vertical slice. A performance number is scoreable only against a **benchmark manifest** (deck and forcing
hashes, effective options, required output files, timer start/stop events) pinned before the run — due
before M1b/P4 scoring; and every residual gap is explained (roofline or latency bound). The manifest also
pins effective dimensions, case dependencies, transfer epochs, cold/warm boundaries and repetitions.
Fidelity is scored against the serial oracle; the 145.3 s MPI operational run is only the P4 time
comparison. A run that silently used the CPU path cannot support a GPU performance claim. Fidelity is
never traded for speed.

## 1. What SWAN's solver is (source facts that drive the design)

- Action balance, implicit upwind in (x,y), Gauss–Seidel in 4 directional sweeps per iteration; at each
  point one linear system in (σ,θ) over the sweep's sector. Dispatch `swanmain.ftn:751-775` → `SWCOMP`
  (`swancom1.ftn:43`, iteration loop 1487, sweep 1698, point call 2000) → `SWOMPU` (2485) [S].
- Structured geographic transport reads the current iterate at axis-aligned upwind slots only (2/3 BSBT,
  +6/7 SORDUP, +8/9 S&L); S&L downwind and corner values come from `AC1`
  (`swancom5.ftn:2151-2184, 2437-2491, 2951-3037`) [S]. **Other paths read more** (§4.1).
- SWAN's OpenMP structured sweep is a row pipeline on `LLOCK` (`swancom1.ftn:1936-2044`); MPI is block
  Jacobi/pipelined; the default unstructured serial order is sweep → front → `flist` vertex → incident
  cell (`SwanVertlist.ftn90`, `SwanCompUnstruc.ftn90:827-884`) [S]. Reference = the serial build.
- Between sweeps/iterations on the master: `DIFPAR`, `SWBIPM`, wave setup (elliptic, **changes depth
  inside the iteration**, `swancom1.ftn:2252-2259`), convergence (`SACCUR`/`SWSTPC`), first-guess switch
  (`PRECOR`: iteration 1 runs IWIND=2 without whitecapping/quadruplets) [S].
- Linear solve per point: division, tridiagonal in θ per frequency (`SOLMAT`), cyclic/penta-diagonal
  (`SOLMT1`, `SWSIP`) with currents or dynamic depth [S].
- Arithmetic is default REAL with double intermediates at specific expressions (breaking, mesh
  gradients, GSE, QCM/FFT) [S]; precision is pinned per expression, not per file.
- Size [M]: 141,979 lines; `swancom1-5` 30.8k, pre-processing 13.7k, output 8.8k, XNL 9.9k, QCM 3.5k,
  FFTPACK 15.1k. Serial oracle builds in 14 s; Haringvliet 16.2 s, 18 iterations.

## 2. Decision A — ahead-of-time compiled native CUDA C++; no JIT, no framework

One core library `libswg` in a restricted C++17 subset, built by CMake+Ninja with `nvcc`/`g++`.
No JAX, no Python in the product, no run-time code generation or library plan compilation.

Rationale: SWAN's start gate, scratch lifetimes and trace requirements need native control; an earlier
JAX route measured > 20 min cold compiles, ≈ 9 s AOT load, compiler-chosen fusion and non-deterministic
cold compiles (its FINDINGS §1, §3). OpenACC on the Fortran cannot give one logical point context per
GPU block; Kokkos/SYCL add build weight and debugging distance for portability needed only in theory.
Any alternative would have to beat the same end-to-end gates to displace this.

Rules:
- **Single-source point routines** `SWG_FN void swind3(const PointCtx&, …)` over explicit views; no
  allocation, I/O, exceptions, virtuals, STL, statics in device code. A simple reference implementation
  of each solver is kept.
- Backends behind a narrow interface (launch, barrier, lane collectives, math): `cuda` (product), `cpu`
  (serial-rank order and OpenMP; debugging, sanitizers, CI, wide precision), `hip` (compile-checked).
- Precision per expression: storage type, literal kinds, conversions and accumulator precision are
  explicit and follow the Fortran expression. The `real` typedef switches the default kind for
  sensitivity builds.
- **Strict first**: ordered sums, precise divide/sqrt, denormals kept, no FMA contraction. `fast`
  variants are separate builds, qualified against the serial oracle on their own.
- Shipped objects contain native `sm_120` code for every reachable kernel. QCM needs the oracle's actual
  transform sizes — even square `ncoz` and, for GEN4 breaking, odd rectangular `myd×mxd` incl. large prime
  factors (`SwanQCM.ftn90:572-641, 883, 2572, 2618`) — in double complex with FFTPACK's signs, scaling and
  axis order: a native general-radix or mixed-radix/Bluestein device FFT, plan data and workspace allocated
  before the solve and charged to R1, coefficients and outputs tested against FFTPACK fixtures. Run-time
  data setup is allowed; run-time compilation/linking, cache-dependent first use and S1 exemptions are
  not. Until qualified, QCM solves take the whole-solve fallback.
- **Kernel profiles are a measured choice**: a compact generic kernel vs a few fixed profiles (standard /
  SIP / heavy) and eager vs lazy module loading are compared on cubin bytes, registers, spills and every
  first-use cost (gate COLD, §5); the simpler passing build stays unless §4.5's criterion selects another.
- **Numeric pin** (gate NUMERIC, §5): the serial oracle's code generation and math linkage are recorded
  (the fingerprinted `serial` executable contains no FMA instructions [M, Astra r4]); a contraction-off
  twin and intermediate/predicate comparisons on transcendental-heavy routines (`SWIND4/5`, `SWCAP`,
  `SINTGRL`, `FRABRE`) precede tolerance calibration. Device `libm` differences are measured, not assumed.
- Provenance on every routine (`// SWAN 41.51 swancom3.ftn:1867-2118 SWIND3`), oracle operation order kept.
- `--serve` keeps one process/context for many cases (immutable capsules in, results out).

## 3. Decision B — SWAN's Fortran front end hosts the GPU core

Phase 1 keeps SWAN's command reading, time loop, boundary handling, nesting, hotfiles and all output
code, built from the pristine tarball plus a small patch set (`host/patches/`). The solve is dispatched
**once per COMPUTE/time-step solve** at the `SWCOMP` call site, after effective settings and boundary
preparation, before unused Fortran solver scratch is allocated.

Interface (`ISO_C_BINDING`; explicit widths, counts, strides, lower bounds, sentinels, units and
direction/frequency conventions; 64-bit offsets, checked products):

```
swg_create(spec) → handle            immutable case data, option table, schedule, admission test
swg_advance(handle, until)           run to a safe boundary (sweep | iteration | solve); returns status + log record
swg_snapshot / swg_restore           complete versioned solve state (for lockstep, replay, CPU fallback)
swg_sync(handle, columns, direction) named host-consumer handoff: columns, owner, epoch
swg_destroy
```

- The **device owns the mutable solve state**; the host receives named columns only when a host consumer
  needs them (output request, boundary check, hotfile, nest export, next COMPUTE). Each handoff records
  the actual read/write slots, the physical column mapping, owner and epoch. Outputs are emitted once.
- **`SNEXTI` is a handoff, not host business** (`swanmain.ftn:7160-7228`): when `NSTATC=1` and
  (`ITERMX>1` or `PROPSC=3`) the full `AC1←AC2` copy happens on the device **before** the boundary
  overwrite; only the flagged `BGRIDP` spectra are scattered, in list order (repeated slots included),
  together with `JHSIBC` and the changed forcing columns at their epochs. Stale host interior values are
  never uploaded.
- **`COMPDA` physical column 1** is the alias of every logical index that resolves to 1 (unrequested
  optional columns; fixed slots such as `JDP1`=7, `JDP2`=8 are separate; `swanmain.ftn:1761-1805`) and
  is really written (`swancom1.ftn:1496-1520, 3432, 5798`): the bridge keeps one real per-point backing
  column and the exact resolved indices; an individual store is dropped only with a liveness proof over
  later readers, host consumers and rollback.
- Host triad tables (`QTRI2`, allocated in `SWPREP` before dispatch, `swanmain.ftn:4458-4494`) are deferred
  only when the Fortran fallback can allocate/populate that epoch before use; host peak incl. fallback is
  budgeted.
- The Fortran host is not re-entrant (saved module state such as `MODGAM`, which a previous case can
  clear and thereby suppress the next case's breaker-index update): each **independent** case is prepared
  from fresh or equivalently restored Fortran state, one instance at a time; saved state is preserved
  **within** a dependent COMPUTE chain; independent cases are batched as complete capsules inside
  `libswg`/`--serve`.
- **Run-time gate** on the normalized state at dispatch (after `ERRCHK`). Some effective options change
  *inside* the solve (PRECOR switches physics for iteration 1 and back, `swancom1.ftn:1613-1642`; scheme
  downgrades; solver branch): the gate admits a solve to the GPU only if **every reachable transition**
  of that configuration is `gpu-validated`. Otherwise the original Fortran solver runs the **whole
  solve** (`fallback=cpu`, reported in PRINT and the run record) or the run aborts (`fallback=none`).
  If an unvalidated path is met after GPU progress, the pre-solve snapshot is restored and the configured
  fallback applied before that path is used.
- Wave setup feeds depth back inside the iteration: such solves take the whole-solve CPU path until setup
  is ported to the device (no in-iteration transfer exception).
- **Capsule**: canonical, versioned, checksummed serialization (schema, reference build, byte order,
  dimensions, completion status; logicals and arrays canonical; no raw struct bytes or pointers), split
  into immutable case data, time-step fields and mutable state. `swg-replay` runs a capsule without the
  host; a native C++ front end (optional, later) only has to produce the same capsule.
- Compatibility claims need round trips: reusing a writer proves syntax; numerical I/O (hotfile restart,
  parent → nest files read by pristine SWAN and back) is tested.

## 4. Decision C — exact-order level-scheduled Gauss–Seidel

### 4.1 Schedule = serial read versions
The specification is the serial oracle: **every read must see the same version it sees in the serial
run.** For each mutable location (AC2 spectra, `JHS`, per-point cached memories, any output-affecting
scalar/array) the schedule preserves the serial writer → reader, reader → later-writer and writer →
writer order. Read-only fields frozen at an oracle epoch need no edge. A task performs its internal
operations in oracle order.

- **Level** of a task = 1 + max level of its predecessors, computed in **actual serial rank**.
  Structured rectangle: signed distance from the sweep start (the anti-diagonal). General graphs
  (repeating seam, unstructured) by the same rule from the conflict graph; every edge strictly increases
  the level. One in-place AC2 field; replay knows the serial producer of every read.
- Unstructured: export the host's actual `fptr/flist` (projection sort with its tie handling, `vu(1)`
  front rule, the full-circle switch to one sweep at iteration 4) and orient the full one-ring conflict
  graph by that rank; the cell loop stays inside the vertex task with its `updated(jc)` flags.
- Known reads beyond upwind transport, each with its rule [S, audit by Astra]:
  cold predictor `SPREDT` (live upwind AC2, two visits with distinct target spectra) · obstacles
  `SWTRCF` (live upwind `JHS`, peak frequency of the upwind spectrum) and `REFLECT` (target point, or the
  stored IEM bound spectrum) · QCM `SWQCWIG` (current AC2 at all five axial points incl. downwind → WAR
  edges, satisfied by non-wrapped anti-diagonals) · GEN4/QC breaking (lagged spatial dissipation, wide
  interpolation footprint on frozen forcing, temporarily overwritten grid globals) · IEM (two linked
  computes with a read-only bound-wave input) · repeating grid (for the wrapped axial transport reads the
  ordinary signed diagonals already order the WAR edge, Δlevel = MXC−k > 0 for k ≤ 3, MXC ≥ 4 — used
  only when the resolved-address checker confirms **all** conflicts of the path; otherwise serial row rank
  or strip snapshot) · permanent-dry slot 1 (immutable zero after verifying entry values) · real dry
  target points (AC2 and `JHS` zeroed when visited, in order) vs a wet target with a missing upwind point
  (`KCGRD(2) ≤ 1 .OR. (.NOT.ONED .AND. KCGRD(3) ≤ 1)`: returns with AC2 and `JHS` **untouched**,
  `swancom1.ftn:3289-3300`) ·
  1-D (KSY=0, virtual transverse point) · unstructured: inactive spectra zeroed **before** the sweeps
  (`SwanCompUnstruc.ftn90:796-811`), GSE and Wigner gradients (one-ring reads in both directions).
- The unstructured projection sort (`SwanVertlist.ftn90:182-215`, O(N²), first minimum of the *current
  swapped suffix*) stays the host's; it is replaced only by an implementation with byte-identical
  `vlist/fptr/flist` on production and tie-heavy meshes and a measured gain (gate MESH, §5).
- **Enabling rule:** a path runs on the GPU only after (a) an instrumented serial **access audit** on
  resolved addresses (module and aliased dummy arguments included) confirms its conflict set, (b) the
  conflict checker proves the schedule against it, and (c) a **permuted-within-level** CPU run and
  **random legal cross-level (topological) orders** match serial. Otherwise the path stays on the CPU.

### 4.2 Batching
Only ready, independent cases are batched (a COMPUTE sequence in one command file warm-starts from the
previous solution and is a chain; a nest depends on its parent; chains are preserved). Each case keeps its own options,
convergence state, iteration log, dry mask, histories and failure status; compatible shapes/paths are
grouped and tiled to memory; converged cases retire at an iteration boundary; ids are stable. Batching is
first-class from M1a (B=1 vs mixed B vs reordered B vs A→B→A in a warm service must agree).

### 4.3 Point kernel
Reference GPU executor (kept forever as control and debug mode): one launch per level, one thread block
(CTA) per task, explicit barriers, whole-point residency across dependent phases. The point-major AC2
field is accessed through **logical strided views**; the canonical host/capsule layout is SWAN's and is
independent of the device layout. Device bin order (direction-fast `[ip][is][id]` as in SWAN vs
frequency-fast `[ip][id][is]`, with padding or staged tiles charged to R1 and every conversion charged
to the handoff) is chosen by measurement **LAYOUT** (§4.5) over an access census of sector transport
gathers, full-spectrum integrals, per-frequency Thomas/cyclic chains, SIP stencils, DCTA pairs and DIA
halos; the decision is repeated with each new physics family. Phases run in the oracle's order:

old/new dispersion when needed → velocities/geometry (`SPROXY`, `SWGEOM`) → `SWPSEL` (before
`SPROSD`/`DSPHER`) → wind parameters → then one of two paths (`swancom1.ftn:3459-3542`):
- *normal visit*: `SINTGRL` (may rescale the target spectrum) and store `JHS` → obstacle handling
  (`SWTRCF`/`REFLECT`) → sources;
- *cold predictor visit* (stationary, iteration 1, no restart): own `JHS`=0 → an **earlier** obstacle
  visit → `SPREDT` → then the normal visit (`SINTGRL`/`JHS` → obstacles again, with the predicted target).

Then `SOURCE`/QC → transport incl. time terms → `SOLPRE` (identity rows outside the sector, snapshot) →
solve → `RESCALE` → `ADDDIS` → limiter → `WINDP3`. Stationary relaxation modifies matrix/RHS before the
solve. Mesh order differs (transport precedes `SOURCE`).

- Lanes across bins for elementwise work; one frequency chain per worker for Thomas with serial
  direction recurrence; serial-order accumulation wherever a fold controls a branch; DIA gathers need
  completed producer slabs.
- `SWDCTA` (`swancom4.ftn:4319-4376`; Haringvliet runs it): parallel over owners (ID, k); each target bin
  k folds its lower partners (1,k)…(k−1,k) **first**, then (k,k+1)…(k,MSC), in serial pair order, with
  separate SAN/SAP accumulators, predicates and interpolants; no partial-sum merges, no unordered
  floating atomics. Required: bitwise bins against the strict reference.
- `SWSIP`: the serial reference loops are kept. Forward/backward wavefronts are admitted only on the
  **executed recurrence DAG** (shifted/wrapped/empty sector limits, endpoint revisits), with frozen
  residual input (the periodic terms `UPPERI/LOPERI` live in the raw residual only), separate ordered
  `BNORM/RNORM` sums and the original stops, `EPSLIN` floor, overflow exit and `AC2OLD` rollback; required:
  bitwise factors, raw residuals, norm histories, stops and restored/output spectra incl. cyclic and
  failure cases. The `ALFA=0` lower planes are elided only after defined-read equivalence (signed zeros,
  0×Inf). Speedups are candidates until measured.
- CTA-per-point vs warp-per-point (several points per CTA on wide levels) is a measured mapping, as is a
  separate heavy path (QC/XNL/SIP) with a bounded scratch pool.
- A phase-major pass over the grid is invalid (integrals, predictor, QC and sources would sample the
  wrong spectrum). Phase splits inside a level are measured when spills or FFT work dominate.
- Frozen per-epoch work leaves the sweep: `SWAPAR` cached by spectral grid, depth and mud at the time
  levels needed (invalidated when setup changes depth); `FAC3WW` at the oracle's cadence; immutable
  per-lambda DIA tables.

### 4.4 State and memory
- AC2 point-major, active points only, one in-place field; AC1 by the host predicate
  (`swanmain.ftn:565-586`); full-size memories (`MEMNL4`, ST6 `MEMSINA/B`, Bragg, QCM) only when the
  effective options need them, at the oracle's epochs (recomputing a cached source from a later spectrum
  would change the physics).
- **Per-option budget** = resident time levels + indispensable history + geometry/forcing + bounded
  concurrent scratch + runtime overhead; published as a table, checked by an admission test before the
  solve; a case that cannot fit takes the configured fallback — the measured CPU path with
  `fallback=cpu` (counts as CPU coverage), abort with `fallback=none`.
- **Triad tables are in the budget** (F=MSC, bytes per slot of `QTRI2`, `swanmain.ftn:4460-4482`): 2F·4
  (ITRIAD 1/11), 4·(F²+F(F−1)/2)·4 (2/3: 24,320 B at F=32 = 5.3× one AC2 at MDC=36), 2·F(F−1)/2·4
  (DCTA collinear: 3,968 B = 0.86× AC2; Haringvliet) or 2·F²·4 (DCTA non-collinear), plus `QTRI1` and
  per-slot `QTL`. Control = the allocated table. Alternative = bounded regeneration per point from the
  **frozen `FAC3WW` epoch inputs** (solve entry when IT=1 or `DYNDEP`; clear-water `KSCIP1`, same
  expression order — not from current `KWAVE/CGO`); promoted if it restores admission or meets §4.5's
  criterion, with bitwise coefficient parity at that epoch and post-step/fallback parity (measurement
  **TRIAD**, first DCTA slice; M1a already records the allocated-table baseline and predicts the peak at
  real dimensions).
- Shared memory is capped at 99 KiB per block on `sm_120`: at 72×45 bins eight full fp32 planes already
  exceed it. Live ranges are derived per sector/halo (identity rows, cyclic reads and whole-spectrum
  rollback can force full range; DIA halos are compacted only to the proven signed range with zero-filled
  halo values); when local live storage does not fit, a preallocated bounded per-slot global scratch is
  used or the configured fallback applies. Reported: requested bytes, high-water, occupancy, traffic.
  Scratch-reduction candidates under §4.5's rule: sector-only matrix bands, compact DIA halos, and
  regenerating `CAX/CAY` at the consuming epoch instead of storing them (sentinel, diffraction multiply
  and current addition preserved, `swancom5.ftn:1060-1096`).
- Scratch per concurrent slot, sized from an option-specific **lifetime diagram** and compiler evidence
  (the oracle's 13-plane velocity slabs and 40-plane `SWMATR` are liveness inputs, not a layout); slot
  count chosen from occupancy, memory and latency with deterministic subtiles of wide levels.
- One arena at create; zero allocations in the solve; reported: device peak, arena high-water, host and
  pinned peak, graph/FFT work areas. No host↔device transfer inside an iteration except the fixed
  convergence record.

### 4.5 Performance plan — candidates, measurements, selection rule
Latency, not arithmetic, is the suspected bound on small grids (Haringvliet ≤ 185 levels per sweep, mean
width ≈ 28–32 tasks; Canairy nest 558 levels per sweep; f32harin 329/408/419 full-conflict levels, mean
width 14–18) [I]; this is measured, not assumed.

- **EXEC** (M1a, same audited 99×89 transport slice, real dry/irregular fronts, B=1 and mixed/reordered
  B=8, warm A→B→A; repeated with heterogeneous point costs when physics lands) compares four executors:
  (1) ordinary launch per level (reference); (2) CUDA-graph replay incl. creation/upload and break-even
  reuse; (3) fully resident cooperative levels with uniform `grid.sync`; (4) a resident **per-sweep ready
  queue** driven by the conflict DAG (dependency counters; no global barrier inside a sweep; cases overlap
  asynchronously). Reported: level width, active bins, duration/skew, critical path, CTA/warp mapping,
  active lanes, sectors, registers/shared memory/spills, atomics per task, empty polls, launches,
  transfers/transposes, scratch high-water, cold wall, steady iteration and batch wall.
- **Queue admission** (executor 4 runs an admitted path only with all of): every serial RAW/WAR/WAW edge
  and the point context preserved; a proven publication protocol — all lanes of the CTA joined before
  completion, device-scope release/acquire carried through **every** predecessor to the last arrival, the
  queue slot published before it can be consumed (reservation ≠ publication); bounded, exactly-once
  dequeue and completion; safe empty-vs-in-flight termination; epoch reset across sweeps and cases;
  stress runs under timeout at G=1 and at the residency limit with delayed publishers, fan-in/out,
  empty and one-task fronts and case retirement; complete task counts; read-producer traces equal to the
  serial audit; **bitwise** strict agreement queue vs level executor, across repeats, shuffles and batch
  orders; and the independent oracle V2. Any missing proof keeps it out. The CPU backend keeps
  serial-rank, shuffled-level and random-topological executors free of CUDA queue mechanics.
- **Selection rule** for LAYOUT, EXEC, kernel profiles, TRIAD and point mappings: pinned immutable builds,
  identical real inputs, ≥ 10 interleaved paired steady runs per B on the locked idle GPU, setup charged
  over the declared reuse count, handoffs included. Among variants that pass F1/D1/S1/R1, a more complex
  variant replaces the reference only if the paired median wall improves ≥ 5 % on B=1 latency or B=8
  batch wall and regresses neither by > 2 % (paired 95 % intervals supporting the bounds). Otherwise the
  reference stays: ordinary levels, one CTA per point, host-order bins. A paired speed ratio needs two
  admitted variants; when the full-storage control cannot be admitted, restored R1 admission is recorded
  as the result. Fairness rules for the manifests: handoff transposes are amortised over a declared
  multi-iteration reuse count (e.g. Haringvliet's 18 iterations); LAYOUT is paired with the fastest
  passing executor, not only with launch-bound levels; a regime-dispatched CTA/warp hybrid may compete as
  one variant. Budgets reported alongside: 45 ms/iteration (B=1) and 48 ms per eight-case iteration.
  A transport-only win does not score P1/P2 and does not settle P4.
- Per-phase tuning by `ncu`/`nsys` evidence. Non-oracle-order modes need an ADR and their own validation
  class; never the default.

### 4.6 Shared state inside a point call
SWAN's thread-private module data and saved variables (`SWCOMM` indices, `COSLAT`, `ICMAX`, `PROPSL`,
test-point state, whitecapping moments, ST6 `RDFSIN`, `WWINT(13:14)`, `PQUAD`/`FAC4WW`, XNL module
state, warn-once latches, error severity) become one logical point context per task. Every item is
classified: **proven dead / task-local / preserved in serial order / path stays on CPU.**
Read-before-assignment in the oracle (e.g. `SINTGRL` moments on zero-energy points,
`swancom1.ftn:5785-6024`) gets last-definition provenance. Oracle values that are undefined or
order-accidental are recorded in `docs/ORACLE_QUIRKS.md` with a decision (replicate / deviate by ADR /
CPU); an undefined oracle value never defines a tolerance, and confirmed upstream defects are reported.
Counters and maxima (SIP failures, limiter/rescale counts, `SWACC` maxima) are reduced after the sweep
with raw count and denominator; the first diagnostic is selected by serial rank.

Oracle behaviour that looks wrong and is **replicated verbatim** (fixtures inspect both sides):
`SPROSD` guards wet/dry on `DEP1` but differentiates `DEP2` (`swancom5.ftn:1413-1443`) · `SINTGRL` keeps
the pre-cap `ETOT_DSIG` next to the post-cap `ACTOT_DSIG` when the breaking cap rescales AC2
(`swancom1.ftn:5803-5874`) · `SACCUR` means are strict ordered fp32 sums in serial order
(`swancom1.ftn:4758-4845`; fp64/tree reductions only as a separately qualified build) · saved `MODGAM`
flips once `ACCUR ≥ PNUMS(37)` and is tracked across iterations, restarts and cases · structured limiter
`HJLIM` (IWIND=4, NSTATC=1) vs mesh `PHILIM`. Undefined-value sites get site-specific canaries and a
reviewed replicate / ADR / fallback-or-abort decision in `docs/ORACLE_QUIRKS.md`: `FRABRE` with ISURF=0
(`KTETA` unassigned; quirk Q1 [M, lane m0-oracle]), `SWBIPM` integer dummy `HSIBC` receiving the real
`JHSIBC` column (`swancom4.ftn:5753-5782`), `BRKPAR` ISURF=7 without a positive peak (`E1/E2` undefined,
`swancom2.ftn:3247-3289`), structured `SWQCWIG` gradients undefined for effective PROPSL=3
(`SwanQCM.ftn90:1608-1652`).

## 5. Feature completeness

- `features.yaml`: every parser command and alias, the **effective** numerical branch after `ERRCHK` and
  dynamic transitions (PRECOR, scheme downgrades at boundaries/obstacles, solver branch, sector cases),
  legal combinations, grid/build applicability, observable output; oracle no-ops, warnings and
  rejections are rows too (e.g. the empty `IBRAG=4` arm; GEN1/GEN2 are real modes). Status:
  `host-io | cpu-only | gpu-implemented | gpu-validated`. Denominator fixed to a reviewed version.
- Coverage evidence: branch/condition witnesses from fixtures, pairwise combinations plus targeted
  higher-order interactions (QC × current × curvilinear; cold predictor × obstacle × high-order scheme);
  the `cov` oracle lists compute lines no test executes. Reported together: row percentage, production
  configuration coverage, unsupported combinations, fallback counts.
- Milestones (hardest and most relevant first; P/S/R measured at each):
  - **M0** oracle frozen and attested, savepoints + parity proof, normalized state and actual visitation
    exported, access audit + conflict checker, host dispatch with whole-solve CPU path, capsule + replay
    of a small fixture; round trip serial solve → hosted CPU → standalone replay. Named M0 measurements:
    **COLD** (fresh process, context, module load, schedule, arena, upload, first executing sweep — each
    and end to end, locked idle GPU, empty caches, PTX JIT disabled; every trial ≤ 0.5 s) ·
    **BRIDGE** (bitwise host/replay handoff parity through two changing-boundary time steps: old boundary,
    overwritten boundary, untouched interior, aliased columns and a forced fallback observed) ·
    **CANAIRY-FLOOR** (the complete 12 × serial parent→nest manifest; one-core `SWREAD`/prep, `SNEXTI`,
    `SWOUTP` incl. `SWOEXA`, boundary serialization/readback and file I/O timed separately on real oracle
    states with solve time excluded; critical-path wall, total host CPU work, bytes, slots) · **NUMERIC** (§2: codegen/linkage
    pin, contraction sensitivity, cliff fixtures) · **MESH** (projection-sort time on f32harin and a
    tie-heavy mesh).
  - **M1a** small structured transport slice through the real command/output path: four sweeps, dry and
    boundary points, point-phase replay, S1/R1, B=1/8, with the measurements **LAYOUT**, **EXEC** and
    COLD per kernel profile (§4.5), conversion and transfer times reported separately. Tests and selects
    the execution model. (COLD is repeated on the actual transform sizes when QCM is admitted.)
  - **M1b** what Haringvliet and Canairy run: SORDUP, DCTA triads with Eldeberky biphase, IQUAD=2,
    Westhuysen/Yan wind + IWCAP=7, JONSWAP bottom friction (IBOT=1), Battjes–Janssen breaking (ISURF=1:
    `FRABRE`/`SSURF`), refraction (IREFR=1: `SPROSD`/`STRSD`/`SOLMAT`), `SWSTPC` stop criterion
    (PNUMS(21)=1), predictor and second-generation first pass, BSBT downgrades, rescale/limiter,
    diagnostics, each with a branch witness; measurement **TRIAD**; spherical CCM and the nest I/O chain,
    with host handoffs re-timed through the hosted GPU run. If the measured host critical path of the
    Canairy set exceeds 3 s, the dominant host consumer (device spectral integrals or parallel host output)
    moves into M1b/M2, qualified against pristine files and nest readback. **Gate `M1-POS`** ("first
    positive results"): Haringvliet and the Canairy parent pass V3 on the GPU and P1 is measured.
  - **M2** non-stationary (S&L, time terms, AC1), currents, cyclic/SIP solvers, repeating seams,
    curvilinear, 1-D, hot restart, setup feedback. Dependency witnesses for unstructured, XNL, GEN4/QCM,
    IEM, ST6 are collected in parallel.
  - **M3–M5** remaining physics, unstructured meshes (corrected front construction), XNL, QCM, IEM.
  - **M6** broad tuning, remaining device-side output (earlier if CANAIRY-FLOOR demands it). **M7**
    optional native front end, HIP execution, multi-GPU.

## 6. Validation

Reference: serial SWAN 41.51 from the pinned tarball. GPU-vs-GPU, CPU-backend-vs-GPU and old versions
are regression/determinism evidence only.

Oracle variants, all **attested** (actual compile lines, flags, compiler, tarball and patch hashes,
executable hash in `oracle/build/<v>.fingerprint`): `serial` (reference) · `ref64`
(`-fdefault-real-8 -fdefault-double-8`; a sensitivity twin, not a proof) · `ref0` (-O0, checks) ·
`inst` (savepoints; parity with `serial` to be proven on bit-preserving payloads — unformatted
state/hotfile — with savepoints on and off, and a non-zero expected savepoint count) · `cov` (gcov,
non-empty data). Status 2026-12-05: `serial`, `ref64`, `ref0` built and fingerprinted; `inst` parity and
`cov` are M0 gates, not yet done.

Ladder: V0 unit (routine in/out at savepoints, branch asserted) → V1 point-phase → V2 sweep lockstep on
**unformatted full state**, both resumed from the same complete state each sweep, plus a run without
re-synchronisation → V3 free run (outputs, point spectra, iteration log, event counters) → V4 real world
(official cases, Canairy parent → nest, non-stationary restart, files exchanged with pristine SWAN in
both directions, buoy sanity) → V5 P/S/R gates. Every source/solver path is tested on a non-zero signal
with limiter/cap activation, blocked bins, coastlines and transitions. Invariants with known regimes:
zero initial action + zero incoming action + zero forcing stays calm (an incoming swell is a valid
transport signal), conservative propagation closes its flux balance, reflection follows geometry,
sinks have the right sign.

Tolerances — **pre-registered per observable, no universal factor**:
- exact: indices, sector masks, event predicates, counts (on strict non-marginal fixtures);
- absolute for calm bins, relative/ULP or norm bounds for energetic bins, action and energy integrated
  separately, circular error with a minimum-energy mask for directions, plus an independent physical ceiling;
- calibrated on designated serial twins/fixtures, then tested on held-out cases; oracle dry/fill
  sentinels are distinguished from non-finites; missing/extra bins, unexpected fills, NaNs and unit
  errors fail.
- Convergence decisions: record numerator, denominator, pre-rounded metric and threshold. On a flip,
  compare forced-equal-iteration trajectories **and** the independently stopped delivered outputs
  (including the next time step/nest); accept only inside registered bounds with the flip recorded; an
  unexplained non-marginal flip is escalated. A match at an earlier iteration never waives a failing
  delivered output.
- Every gate has a mutant it must kill (AC1↔AC2 at a corner, reversed wrapped ordering, missing `JHS`
  update, output transpose, stale per-case state, forced CPU fallback; rescaled `ETOT_DSIG`, `DEP2`
  instead of `DEP1` in `SPROSD`, skipped `SNEXTI` AC1 copy, skipped boundary scatter, and FTZ/contraction
  on a fixture with a disassembly-backed sensitive expression and a subnormal witness) with the expected
  failed assertion.
- **Threshold cliffs** get fixtures on both sides with intermediate witnesses: `SWPSEL` projected
  velocities ≥ 0 at signed zero (`swancom5.ftn:557-569`), `RESCALE` on a negative subnormal
  (`swancom1.ftn:8294-8317`; pre-FTZ value captured), DIA `SFNL > 0` split (`swancom4.ftn:1480-1546`),
  `FRABRE` near B=1, `KSCIP1` at SND=2.5 and the shallow cutoff (`swanser.ftn:698-717`), `ISPK` near-ties.
- Haringvliet is a registered convergence-margin case [M]: 4,973 of 4,999 wet points (99.48 % after the
  CEILING-to-hundredths metric) at iteration 17 vs 99.50 % required — **one** point decides the stop.
  Every Haringvliet comparison runs forced-18-iteration and independent free-stop, with raw counts.
- Tolerance and fixture changes are locked to independent review + ledger DECISION.

## 7. Debuggability

- **Lockstep/shadow as two isolated processes**: the `inst` oracle writes unformatted per-sweep state;
  the GPU run consumes it, re-syncs or free-runs, and reports the first divergence in solver order
  (pre-/post-sweep operators and host handoffs included). No two solvers in one address space.
- **Point replay** from a capsule holding the **entry versions** of everything the task reads (stencil,
  local spectrum, masks, columns, case globals, phase inputs): CPU replay, GPU replay and the
  instrumented Fortran fixture are compared phase by phase.
- **Event-flip diff**: per point the discrete decisions (`ANYBIN`, `NEGVAL`, `ISPK`, `PROPSL` downgrade,
  `SFNL` sign, breaking cap hit, `LCONV`) are logged with inputs and producer; the tool reports the first
  flip in **serial rank**, independent of executor arrival order.
- **Executor differential**: the same strict binary under level and queue executors must give identical
  canonical bytes; a difference implicates ordering/state, localised with producer/version traces and
  the CPU/oracle controls.
- **Bisecting hashes**: ordered phase/level hashes locate the first differing level; restore the last
  verified boundary and capture a bounded read/write trace (producer rank, array/column/bin, matrix
  bands, residuals, limiter decision, first non-finite). Rank is recorded separately from storage index.
- **Schedule modes**: serial-rank order and shuffled-legal-level order on the CPU backend; a result
  that changes under a legal shuffle is a missing edge.
- **Build modes**: strict vs fast; wide-precision sensitivity; debug (NaN-filled slots, canaries,
  initializedness checks, forced sync after each launch); Compute Sanitizer memcheck/initcheck/racecheck/
  synccheck jobs; ASan/UBSan on the CPU backend.
- **Counters instead of silent repair**; determinism test (same binary/device/input → same bytes).
- **Provenance in every artifact**: build and cubin ids, flags, device/driver, effective options, source
  pins, input checksums, storage map, schedule, case/step ids.
- **Honest process**: critics reproduce from clean artifacts through the user-facing CLI with a witness
  that the intended backend and branch ran; strict replay and production fast binaries are separate jobs
  and each report states exactly which comparison was made.

## 8. Open items

- Decided by measurement, not yet known [U]: device bin order (LAYOUT), executor (EXEC), kernel profiles
  (COLD), triad table vs regeneration (TRIAD), Canairy host floor (CANAIRY-FLOOR), P1–P4 realism.
- Per-option memory table and slot lifetime diagram (M1a/M1b). - `ORACLE_QUIRKS.md` entries as the audit
  finds them (`SINTGRL` stale moments, ST6 first-guess `CDRAG`, Q1 and the sites of §4.6).
- Unstructured single-case latency (f32harin 329–419 full-conflict levels, mean width 14–18 [M]).
