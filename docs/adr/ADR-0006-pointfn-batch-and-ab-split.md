# ADR-0006 — Unified `PointFn` / `Workspace` Contract, Conditional A/B Split, Per-Case ADR-0005 Layout & FP-Profile Packaging

- **Status:** **ACCEPTED** (`2026-12-06`, `L0081`; reviewed by `gpt-6.2-astra` in `docs/consortium/adr0006_review_astra.md` — `APPROVE WITH REVISIONS`, ALL revisions adopted verbatim)
- **Date:** 2026-12-06 · **Supersedes/Amends:** `docs/KERNEL_DESIGN.md` v1.6 §4.2, §4.3, §4.5, §4.6; `ADR-0002` §2–§3; `ADR-0004` §3–§4; `ADR-0005` §2.1–§2.2
- **Motivation:** `docs/consortium/kernel_review2_fable.md` + `roadmap_review1_fable.md` + `adr0006_review_astra.md` (splitting `m1a-perf` into `m1a-tmpl` on the **unsplit point** + `m1a-speed` in parallel so M1b physics unblocks immediately while preserving zero-rewrite ADR-0005 readiness and roofline speed).

---

## 1. Unified `PointFn`, `Workspace` & Replay Contract

Unify `Backend`/`ProbeViews` and `TExec`/`TViews` behind ONE templated `Executor<PointFn, LayoutPolicy, FpProfile>` contract, keeping **one CTA per point, direction-fast levels** as the permanent control:

```cpp
template <class LayoutPolicy, class FpProfile, class SpillPolicy = NoSpill>
struct PointFn {
  template <class Views, class Workspace, class Lane>
  SWG_FN static void run(const Views& views,
                         CaseHandle c,    // small logical/slot/ordinal handle
                         TaskHandle t,    // small task/rank handle
                         Workspace& ws,   // exclusive SMEM or bounded fallback view
                         Lane& lane);
};
```

- **Small handles, pointer-backed state:** Pass small slot/rank handles; resolve shared tables once; keep large parameters, counters, and scratch behind pointers.
- **One `src/core/lane.h` (`SerialLane` / `WarpLane` / `BlockLane`):** Specify worker identity, mask, leader, exclusive workspace lifetime, and uniform barrier participation. Join every producing lane before queue publication. All blocks (including empty workers) must reach cooperative grid barriers. Block shape comes from the capability record (never hardcoded `128`/`32`), device ordinal from the session spec (never `cudaSetDevice(0)`).
- **Declared instantiations & `ptxas` accounting:** Instantiate a declared list of supported layouts, profiles, and mappings plus a generic shape. Keep spill instrumentation in validation targets only. Inspect per-entry `ptxas` registers, local spill loads/stores, dynamic SMEM, actual occupancy, cubin size, and cold start vs matched control. Zero global slots for SMEM-resident kernels; bounded `min(ready_instances, admitted_workers)` exclusive fallback slots with chunking (never modulo aliasing).
- **Compile-time `LayoutPolicy` (`ADR-0002` row 3):** Replace runtime frequency strides **only after** both dir-fast and freq-fast AOT paths pass canonical upload/download, repeated download then resumed solve, graph reuse, and existing probe/transport tests. Preserve M0 probe callers, queue atomics, checker, stress mutants, and checked launch/retirement logic. Charge out-of-place layout conversion bytes/time at dispatch.
- **Full phase metadata & D1 replay:** Every phase header in `src/phys/<routine>.h` declares per effective branch: **resolved reads, writes, aliases, producing epoch/rank, scratch lifetime, residency class (`LatencyTile` vs `BulkScratch`), and publication point** (a boolean `reads_upwind` is insufficient because it misses WAR and shared-state conflicts). Replay captures case/generation, step/iter/sweep, serial rank, phase/bin, both nodes' actual entry versions (when split), raw handoff, masks, bands, and pre/post guard state; compare spill-on/off final bytes **and** phase snapshots against attested oracle savepoints (stale input or missing handoff word must fail at its first phase).

## 2. Conditions for Promoting an A/B Task Split (in `m1a-speed`, NOT `m1a-tmpl`!)

**`m1a-tmpl` launches on the UNSPLIT point.** Narrowing `KERNEL_DESIGN.md` §4.3 to a two-node `A(i)`/`B(i)` split is a conditional optimization in `m1a-speed` subject to ALL of the following invariants:

1. **Initial whitelist:** ONLY the existing transport admission predicate (`tcase.cpp:392–455` + table/sector checks), non-predictor visits first. Every unproved branch uses the unsplit admitted path or whole-solve CPU fallback.
2. **Exact readiness condition (NO blanket "all A ready at sweep start"):** For each executed branch, `A(i)` is ready ONLY when **every** read sees its serial last writer (including earlier phases of this visit) and every visible write preserves earlier readers and competing writers; keep intermediates private until legal publication or add actual RAW/WAR/WAW edges (including edges into `A`).
3. **SWAN 41.51 serial-dependency invariants that MUST be respected:**
   - Dry targets zero `AC2` and `JHS` at their serial visit; wet target missing upwind returns with both untouched; honor `IDTOT=0`, `ACUPDA`, permanent slot 1, actual `PROPSL` downgrades, `SPROXY`/`SWGEOM`→`SWPSEL`→`SPROSD`(slots 1–5 on `DEP1`, gradients on `DEP2`)→`DSPHER` (`swancom1.ftn:3039–3234,3289–3414,3636`, `swancom5.ftn:557–569,1413–1443`).
   - **Cold stationary `ITER=1 && ICOND!=4`** runs predictor (`WINDP1`, `JHS=0`, obstacle 1, `SPREDT` live 2/3 → selected own bins, `SINTGRL`/`JHS`, obstacle 2): MUST stay unsplit absent a separate dependency proof. Independently, `PRECOR` (`IWIND>=3`, stationary, `ICOND!=4`) substitutes `IWIND=2, IWCAP=IQUAD=0, PNUMS(20)=1e22, PNUMS(30)=0` on iter 1 and restores all five on iter 2 per case (`swancom1.ftn:1453–1458,1613–1644,3423–3542`, `swancom5.ftn:4565–4598`).
   - **`SINTGRL`** can cap the whole own spectrum when `ACUPDA && ETOT>EMAX && ISURF>=1 && IQCM==0`; preserve pre-cap `ETOT_DSIG`, post-cap folds, zero-energy last defs, `GAMBR`/`MODGAM`, aliases. `SWTRCF` reads live neighbor `JHS` and upwind spectrum (`swancom1.ftn:5803–5874,5904–6013,7403`, `swancom2.ftn:1693–1755,2183–2193`, `swanser.ftn:3069,3158,3440`).
   - **`SOURCE` & `ACTION`:** Split expressions inside `ACTION` (keep live upwind gather `2/3` BSBT, `2/6,3/7` SORDUP, `STRSD` off-sector own-bin `RHS12` then `RHS23` *after* source/spatial/time RHS, and exact Thomas back-sub/RESCALE/ADDDIS/limiter/`WINDP3` in `B`). Factor ONLY the final diagonal/lower/upper after all source, transport, spectral, and `SOLPRE` terms. Keep S&L outside M1a (`swancom5.ftn:2148–3035,3950–4033`, `swancom1.ftn:3547–3816,6182–6465`).
4. **Proof & budget requirements:** Split-node serial access traces, resolved conflict checker, shuffled within-level + random topological CPU runs, strict GPU V2 resync + free-run + V3, early-publication & RHS-order mutants.
   - **Physical DRAM traffic (`≤ 1.25 Q`):** On Haringvliet (19,447 visits/it, `Q = 143.57 MB`), writing+reading a `4,608 B` global tile = `179.22 MB/case` logical traffic (> `35.89 MB` margin above `Q`) `[I]`. Measure physical DRAM reads+writes (incl. sector amplification, queue, convergence) at B=1 & B=8; credit cache reuse ONLY with evidence; bound outstanding tiles and charge to R1.
   - **Deadlock freedom for resident/parked CTAs:** A parked CTA retains registers, SMEM, and a worker; require bounded reservation with a proven runnable producer at every frontier (or run A only for B-ready work / recompute), re-prove ADR-0001 progress/termination in the expanded DAG, and stress 1 resident worker + full residency + delayed fan-in under timeout before timing.

## 3. Per-Case Stable-Slot State & One-Session Scope Boundary

- **Owned by `m1a-tmpl` (1 session):**
  1. Unsplit executor adapters (`levels`/`graph`/`coop`/`queue`), phase/replay interface, checked active list (`0/1/63/64/65` + slot 64 executing real distinguishable transport + sparse/reversed slots + no-mutation rejection), `G=1` direct view (verified zero dependent group load), and per-case `CaseState` separating **logical ID, resident slot, and compact ordinal**.
  2. Per-case private state: `AC1`/`AC2`, writable `COMPDA`, parameters, step/iter, predictor/`PRECOR`, `MODGAM`, histories, status, reserved margin record, and exact per-case event counts (count repeated bin events exactly; reduce first diagnostics by serial rank; a per-task OR suffices ONLY for existence predicates!).
  3. Split `TTask`: shared immutable geometry (`TTaskGeom`: neighbor IDs incl. geometric slots 6/7 on downgrade, actual rank, metrics) + epoch-keyed per-group state (`TTaskState`: flags, wetness, effective scheme, sector bounds/masks, tables keyed by actual depth/forcing/param/sweep epochs; preserve safe structural DAG for rewetting).
  4. **Queue membership frozen per sweep:** Queue encodes `compact_ordinal * ntasks + task` with fixed map through completion; after the last sweep, drain, stop/reduce, retain retired outputs until consumers finish, validate the full next list before mutation, upload/patch graphs transactionally (or invalidate plan on failure), reseed roots/tickets/indegrees/done/error/histories on reuse; check distinct slots, `capacity*tasks`, expanded node/CSR counts, and `instances+workers` in wide arithmetic before launch (`ready_queue.h:rq_final_ok`, `backend_cuda.cu:171,187–205,419–446`). Per-case `iter` NEVER authorizes mid-epoch refill!
  5. Keep existing host `INSAC`/`SWSTPC` reference in `m1a-tmpl`; use a validation batch driver now (`swg-replay --batch` validation path).
- **Owned by `m1a-speed`:** Device-side `INSAC`/`SWSTPC` convergence reduction (single owner; exact ordered folds, 3-level histories, CEILING, raw wet/converged counts, pre-registered diagnostic margin ε, isolated case-local failures vs shared-device invalidation), SMEM latency tile, conditional A/B split, matched empty-`PointFn` executor selection, roofline witness.
- **Deferred to `m2-inverse`:** `G>1` runtime groups, on-GPU `update_bathymetry()`, async refill, public `swg_batch.h` C ABI freeze, public batch CLI.

## 4. FP-Profile DSO Packaging, Promotion Gates & Class-A/B Guardrails

- **Separate DSO per FP profile (K8):** Build every profile-sensitive host/device object (incl. static core members) with its profile's flags and explicit profile type. Distinct SONAMEs/build IDs (`libswg_host.so` strict vs `libswg_host_prod.so` prod), hidden C++/inline/device visibility + export map exporting ONLY the C ABI, one DSO per process (incl. transitive loads). Verify `NEEDED`/loaded profile, dynamic exports, cubins, contraction, and zero validation hooks in BOTH installed release libraries. On-device `prod`-vs-`strict` phase diffs run on identical captured GPU inputs in separate processes; `prod` F1 qualification requires pristine-serial observable gates. Pin oracle `libm`/`libgfortran`/IFUNC/FP env in `cmake/oracle_pin.txt` (K6, in `m1b-math`).
- **`m1a-tmpl` Merge Gate:** Complete original strict transport gate (mutants, D1, F2, S1 cold ≤ 0.5 s, R1 B=8 ≤ 205 MB, zero loop allocs), all enabled executor/layout paths vs control, V0/V2/V3 vs pristine, mixed/reordered B=8 vs singles, `0/1/63/64/65` + slot-64 real transport + sparse/reversed + no-mutation reject + unchanged retired cases + download/resume + failed graph update, AND pre-registered paired non-regression bound (with CI) on immutable builds on idle locked GPU at B=1 & B=8 (inconclusive → control stays).
- **`m1a-speed` Gate:** Freeze phase interface & disjoint file ownership before M1b branches. Matched empty & real `PointFn`, ≥ 10 interleaved pairs, setup/conversions charged, F1/D1/S1/R1 intact; §4.5 (`≥ 5%` gain at one B, `≤ 2%` regression at both, 95% paired CI) selects candidate. Closing the roofline milestone separately requires a timed legal same-class witness, physical bytes `≤ 1.25 Q`, wall `≤ 1.5 L` at BOTH B, Astra review, and ledger freeze under ADR-0004 (uncertified rows stay unscoreable; requalify after each physics family).
- **Two-Tier Critic Guardrails (Class A vs Class B):**
  - **Class A (`MERGE-BLOCKER`):** Any reachable wrong result, memory/order/progress failure, or false PASS in admission, fixtures, resume, replay, or scoring; shared code under an already-validated row; new executor under a validated row; direct batch/replay entry or `prod` DSO bypassing a row debt table. **Unknown reachability is Class A.** A round limit changes escalation, NEVER severity.
  - **Class B (`DEBT`):** Requires **demonstrated isolation**: record owner, affected combinations/builds, enforcing predicate, closure test, promotion blocker + release-negative tests through every applicable entry and both profiles proving refusal or clean CPU fallback. Validation-only switches must be absent from shipped objects. Manager flips ONLY the exact independently reviewed combination after debt closure, full clean gate, and ledger `DECISION`.
