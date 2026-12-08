# ADR-0007 — Unstructured Meshes (`OPTG=5`): Exact Serial Sweep DAG, Host Export, Phase-2 Kernel Plan

- **Status:** PROPOSED (lane `m4-unstruct-dag`, 2026-12-08; needs a cross-family critic and a manager `DECISION`)
- **Scope:** Full Release (Release 2). No `features.yaml` row changes; `OPTG=5` stays on SWAN's own Fortran path.

## 1. What SWAN 41.51 does (source-read [S])
- **Vertex lists** (`SwanVertlist.ftn90:177-215`): `asort` (user `SORT`, else mean boundary wave / wind direction,
  `swanmain.ftn:4240-4275`) is shifted by `-PI/nsweep`; per sweep `s` vertices are selection-sorted (MINLOC, REAL*4)
  by `x·cos(sdir)+y·sin(sdir)`. `nsweep = 3`, or `4` without refraction / without QUAD+WCAP+SURF / OFFSRC (`swanmain.ftn:4019-4033`).
- **Graph fronts** (default build, `switch.pl` without `-fixfront` → `!GRAPH`, `SwanVertlist.ftn90:219-342`):
  `level(k) = 1 + max level(vu(1))` over upstream `vu(1)` only; `flist` = vertices grouped by level, `vlist` order inside.
- **Sweep loop** (`SwanCompUnstruc.ftn90:827-1353`): `n = nsweep` for `iter < ITSWP=4` (or `.NOT.FULCIR`), else `n = 1`
  (the list of sweep 1, full-circle direction range). **Serial order = `flist(:,swpdir)`.** For each active vertex and each
  cell around it that intersects the sweep (`th1/th2` test `:948-981`, otherwise `CYCLE`), `SwanTranspX` reads the
  **current** `AC2` of the two other cell vertices (`SwanTranspX.ftn90:130-131`; `SwanGSECorr` reads the same 1-ring);
  the point solve writes `AC2(:,:,ivert)` and `ivert`-indexed state only. Inactive vertices (`DEP2 <= DEPMIN`) are
  zeroed before the sweeps and never written in them.

## 2. Decision — the schedule
- **Exact DAG** (`src/sched/unstruct_dag.{h,cpp}`): tasks = active vertices in `flist` order; one conflict edge per
  distinct read `(k reads u)` through a cell inside the sweep, oriented by serial rank — **RAW** when `u` precedes `k`
  (new value), **WAR** when `u` follows `k` (old value). Built with the existing `dag_from_conflicts` / `check_dag`
  (`src/sched/dag.h`); levels = longest path. Every topological order, hence every within-level permutation,
  reproduces the serial read versions.
- **SWAN's own graph fronts are NOT a valid schedule** for exact serial reproduction: they ignore WAR and the
  `vu(2)`-only boundary edges, so its OpenMP `omp do` over a front may race (consistent with FINDINGS S2). Ported
  only as a diagnostic (`swan_graph_fronts`, `same_front_reads`).
- **Proof obligations** (`check_schedule`, `tests/exec/test_unstruct_dag.cpp`): reads re-derived from the mesh alone;
  (a) `check_dag` passes; (b) every read has `level(from) < level(to)`; (c) zero same-level pairs; (d) hash-solver
  replay serial vs seeded within-level permutations bitwise equal, read versions equal. Mutants (dropped edge, merged
  level, SWAN fronts as schedule with same-front reads) must be rejected. Run on synthetic jittered meshes and the
  three fixture meshes, all `nsweep` sweeps + the `n=1` sweep + random dry / partial-mask variants.
- **Mask:** the per-(vertex, cell) "cell in sweep" bit is exported by the host using SWAN's exact REAL expressions;
  the all-cells mask is a conservative superset and always valid. A host mask bit wrongly 0 would drop a real read →
  Phase 2 must check the exported mask against an instrumented-oracle access trace before any device use.

## 3. Host export (`host/src/swghost.f90` `PUT_UNSTRUCT`, `OPTG=5` only)
`UNS.TOPOLOGY`, `UNS.VERTXY(2,nverts)`, `UNS.VATTI(2,nverts)` (VMARKER, VBC), `UNS.CELLV(3,ncells)`, `UNS.VCELL.PTR(nverts+1)`
+ `UNS.VCELL(nnz)` (SWAN `jc` order), `UNS.NSWEEP/ITSWP/FULCIR/ASORT`, `UNS.VLIST/FLIST(nverts,nsweep)`, `UNS.NFRONT(nsweep)`,
`UNS.FPTR(maxfr+1,nsweep)`, `UNS.SWPMASK(nnz,nsweep)`, `UNS.SWPMASK1(nnz)`. SWAN 1-based ids. `SWEEP.COUNT` stays `0` for
`OPTG=5`, so the gate's decision is unchanged (fail-closed); the structured branch (`OPTG≠5`) is byte-for-byte untouched.

## 4. Layout and R1 footprint (per vertex `V`, cells `C≈2V`, CSR `nnz≈6V`) [I]
`AC2/AC1` `MDC·MSC·4 B/V` (4.6 KB at 36×32 — dominant, as structured). Topology: `CELLV 12 B/C`, `VCELL` CSR `≈28 B/V`,
masks bit-packed `(nsweep+1)·nnz/8 ≈ 3 B/V`, level CSR `4·(nsweep+1) B/V`, per-(cell,vertex) geometry (`rdx1,2 rdy1,2 th1,2`
REAL) `72 B/C`. At `V=10^6`: topology+geometry ≈ 0.2 GB vs `AC2` 4.6 GB → within the R1 arena model.

## 5. Phase 2 (`m4-unstruct-kernel`, after this ADR is accepted)
1. Instrumented-oracle access audit + conflict checker for `OPTG=5` (design §4.1/§4.6): confirm the AC2 1-ring read set,
   classify COMPDA columns and the reductions (`acnrms`, `inocnt`, `nflim/nrscal`); savepoints per (iter, sweep, vertex).
2. Point function = SWAN's cell loop at one vertex (SwanSweepSel/PropvelX/S/TranspAc + existing source physics), executor
   = level launches or the ADR-0001 ready queue on this DAG; `CROSS`/obstacles, `DIFFRAC`, MPI stay fail-closed.
3. Gate: `0` bit diffs vs serial on `m4_unstruct_{prop,coastal,fullphys}` (hotfile, `.mat`, accuracy log), then a
   speed gate against the card's `L` (ADR-0003).
