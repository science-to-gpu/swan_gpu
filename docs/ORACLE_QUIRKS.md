# ORACLE_QUIRKS — pristine SWAN 41.51 behaviour that is undefined, order-accidental or looks wrong

Owner: lane m0-oracle (candidates and measurements). **Decisions (replicate / deviate by ADR / CPU path) are the
manager's** — the "proposal" lines below are proposals. Design authority: `docs/KERNEL_DESIGN.md` §4.1, §4.6.
Labels: [M] measured (artifact named), [S] read in the source, [I] inferred. Line numbers are those of the
pristine `.ftn` files unless a `.f` file of a build is named.

Rule (design §4.6): an undefined oracle value never defines a tolerance. Machine-readable masks live in
`tools/swgio/quirks.py` (`undefined_mask` = differs between two runs; `quirk_mask` = additionally the
reproducible but order-accidental dead values); `tools/swgcmp` reports every masked element with its quirk id.

## How the candidates were found

1. **Determinism of the savepoint oracle** (`oracle/tools/parity.py`): two runs of `inst` on every suite case,
   record-wise bit comparison. Anything that differs is an undefined value (Q1) or an instrumentation bug.
2. **Access audit** (`oracle/tools/swg_audit_rt.c`, `tools/audit/conflicts.py`): every load/store of the
   serial run on resolved addresses, per point task; a read whose producer is another task of the same sweep and
   that is not grid state is a shared-state candidate (Q2, Q3); a task-stack word read before the task wrote it
   is an undefined-local candidate (found Q1 independently on `refrac`).
3. **Run-time-check twins**: `ref0` (`-fcheck=all -ffpe-trap=invalid,zero`) and `chk0` (same without the pointer
   check) on pristine source.

Limits of the audit [S]: accesses inside libgfortran are not traced; locals kept in registers are invisible;
shadow granularity is 4 bytes; WAR on non-array storage is recorded for the highest-level reader only;
unstructured sweeps are logged but not level-classified. Audited: `refrac` (iterations 1–2), `haringvliet01`
(1–3), `canairy_parent` (1–2 and 2 with code addresses). A path not exercised by these cases is not audited.

## Undefined values

### Q1 — `FRABRE` with ISURF = 0: breaker fraction from an unassigned `KTETA` — CONFIRMED [M]

- **Site.** `SINTGRL` calls `FRABRE(HM, ETOT, QB(KCGRD(1)), KTETA)` whenever `ETOT > 0` and `ISURF ≠ 4`
  (`swancom1.ftn:5995-6001`); `FRABRE` computes `B = SQRT(8 ETOT/HM²) / SQRT(KTETA)` (`swancom2.ftn:1743-1744`).
  `KTETA` is assigned only by `BRKPAR` under `ISURF > 0` (`swancom1.ftn:5944-5949`); with ISURF = 0 it is an uninitialised word of
  `SWOMPU`'s frame (and `HM = 100.`, `swancom1.ftn:5990`).
- **Which values occur [M].** Only 0 and 1: in the `inst` runs of the seven ISURF = 0 cases (refrac, slancur,
  shoal01–04, ring) every recorded `QBLOC` and every element of `COMPDA(:,JQB)` after every iteration is exactly
  0.0 or 1.0 (e.g. ring: 25 711 × 1.0, 65 576 × 0.0; no NaN, nothing in between). 1.0 is `FRABRE`'s `ELSE` branch
  (garbage makes `B ≥ 1` or NaN); 0.0 is the initial value where `ETOT ≤ 0` or the garbage happens to give
  `B ≤ 0.2`. The intended value (KTETA = 1, HM = 100) would be 0 everywhere.
- **Run-to-run [M].** Two runs of the same executable can differ in these values on any ISURF = 0 case, and
  which cases differ changes from run pair to run pair: `ring` and `shoal03` in the first proof, `ring` alone in
  the gate run at 6e68a8c, `refrac`, `slancur`, `shoal03`, `ring` in the critic's run, `refrac` and `slancur` in
  the proofs now committed (39–55 masked record comparisons per case, 0 unexplained). A savepoint file hash of
  such a case is therefore not reproducible; the proof is the record-wise comparison outside the masked values.
  With `-ffpe-trap=invalid` the read traps: `chk0` aborts `refrac` in `FRABRE` (`swancom2.f:1744` ← `SINTGRL`
  `swancom1.f:5999`).
- **Does any output bit depend on it? [M] not in the suite.** Canary variants on pristine source that *define*
  the value (`oracle/tools/canary/q1-qb-{one,zero}.patch`: `KTETA = 1.E-30` → QB = 1, `KTETA = 1.` → QB = 0;
  executables 8dba503d…, 74453b24…): on all seven ISURF = 0 cases **every output file including the unformatted
  hotfile is byte-identical to `serial`** for both extremes, same iteration counts (the canaries' effect on QB is
  [I] by construction, not separately recorded). Four further runs (serial, inst off/on/on2) agree as well.
- **NOT universally dead [S]** (critic review 2026-12-05 agrees; decision L0021: QB is not computed with
  ISURF = 0, such inputs go to the CPU path unless a fixture pins them). It has two consumers:
- **Where it could reach an output [S].** (a) the limiter (`PHILIM`/`HJLIM`): `IF (QB_LOC.LT.PNUMS(28))` guards the limit on
  *decreasing* action (`swancom1.ftn:7990`, `8132`; `PNUMS(28)` default 1.0, so QB = 1 switches that limit off)
  — the canary pair shows no effect of that guard on the suite's ISURF = 0 cases; (b) the output quantity
  `QB` (`swanout1.ftn:2435-2441`) if requested with breaking off. Not exercised: no suite case combines
  ISURF = 0 with wind/quadruplet growth under the limiter or requests `QB`.
- **Masks.** `pt.intgrl.QBLOC` and column `JQB` of every `COMPDA` record when the recorded ISURF is 0.
- **Proposal.** Port computes QB only when ISURF > 0 and treats `QB`/`JQB` as undefined otherwise; the feature
  gate rejects (or routes to the CPU path) ISURF = 0 combined with a limiter path that reads `QB_LOC`, and output
  `QB` with breaking off, until a fixture pins the behaviour. Site canary: the `q1one`/`q1zero` pair must both
  equal `serial` for any ISURF = 0 fixture that is admitted. Upstream defect report candidate.

### Sites named in design §4.6 — NOT exercised by the suite [S]

| id | site | what is undefined | exercised | proposal |
|---|---|---|---|---|
| U2 | `SWBIPM`, `swancom4.ftn:5753-5782` | dummy `HSIBC` is declared `INTEGER(MCGRD)` but receives the REAL column `COMPDA(:,JHSIBC)`: `HSIBC(IND).GT.1.E-25` compares the bit pattern of a REAL read as INTEGER (true for every positive float, false for 0 and for negative values — incl. −0.0) | no (needs triad biphase option `PTRIAD(9) ≠ 0`) | replicate the bit-pattern test verbatim behind the feature gate; fixture with a point whose `HSIBC` is tiny-positive, zero and negative |
| U3 | `BRKPAR` ISURF = 7, `swancom2.ftn:3247-3289` | `E1`, `E2` assigned only when a spectral peak exists (`ISIGM > 0`); `ISIGM` starts at −1, so the guard `ISIGM.EQ.0` never fires and a zero-energy point evaluates `E2.GT.0.35*E1` on unassigned locals | no (no ISURF = 7 case) | CPU path / fail closed for ISURF = 7 until a fixture with a zero-energy wet point exists; canary = defined `E1 = E2 = 0` vs oracle |
| U4 | `SWQCWIG`, `SwanQCM.ftn90:1608-1652` | structured gradients undefined for effective PROPSL = 3 | no (no QCM case) | QCM stays on the CPU path (design §4.1 already lists its wide read set) |

Also [S], harmless: `FRABRE` leaves `QO` unassigned when `B > 1` (not read on that branch).

## Order-accidental values (reproducible in serial order, never consumed)

### Q2 — `SINTGRL`: stale whitecapping moment `ACTOT` on zero-energy points — CONFIRMED [M+S]

- **Site.** With `ETOT ≤ 0` the `M_WCAP` moment block is skipped but `AC2TOT = ACTOT` is still executed
  (`swancom1.ftn:6024`): `ACTOT` holds the value of the last task that had energy.
- **Measured.** Audit: task reads of static `__m_wcap_MOD_actot` whose producer is another task of the same sweep
  — `haringvliet01` 4 reads in iteration 1 sweep 1; present on `canairy_parent` (classified `HAZARD`, shared
  flow). No such read in iteration 2 of `canairy_parent`.
- **Consumed?** [S] `AC2TOT` is not used after `SINTGRL` in `SWOMPU`; `SWCAP` (`swancom2.ftn:2468-2472`) and
  `SWCAP8` (`swancom2.ftn:2821-2825`) both return on `ETOT ≤ 0` before they touch `ACTOT`. This holds for a
  finite `ETOT ≤ 0`; the port's task-local treatment is conditional on the poisoning canary of decision L0021.
  [S, open] `SIGM_WAM` (same module, read by `SSURF` `swancom2.ftn:2107`) is not reset at entry either — not
  observed as a stale read in the audited cases; needs a fixture with ISURF = 5/6-type breaking on a point that
  loses its energy.
- **Schedule consequence [M].** In the `swg-conflicts 2` export the scalar is a shared state with flow edges:
  lane m0-core's checker (`src/sched` @5734de3) rejects `haringvliet01` iteration 1 sweep 1 (87 of its WAW/RAW
  edges cross anti-diagonals; the other 11 audited sweeps are proven) and proves it once the flow edges of this
  dead value are omitted (`conflicts.iter1.sweep1.quirks.txt`).
- **Mask.** `pt.intgrl.AC2TOT` when the task's `pt.intgrl.ETOT ≤ 0`. **Proposal:** task-local moments; do not
  replicate the stale value (proven dead for `AC2TOT`); keep `SIGM_WAM` on the review list.

### Q3 — `CAS`/`CAD` outside the sweep sector; `DSPHER` accumulates them — CONFIRMED [M+S]

- **Site.** `SPROSD` writes `CAS(ID,IS,1)`, `CAD(ID,IS,1)` only for `ID = IDDLOW−1 … IDDTOP+1`
  (`swancom5.ftn:1585-1642`); the other directions of the shared work arrays (allocated once in `SWCOMP`,
  `swancom1.ftn:1209`) keep what an earlier task left. With spherical coordinates and refraction on, `DSPHER`
  then executes `CAD(ID,IS,1) = CAD(ID,IS,1) − …` for **all** ID (`swancom5.ftn:1915-1922`), i.e. it reads the
  leftovers and accumulates its correction over the tasks in serial order. Slices `2…MICMAX` are never written.
- **Measured.** `canairy_parent` audit with code addresses (iteration 2): the only statement that reads a `CAD`
  word produced by another task is `DSPHER swancom5.f:1921` (44.3 M such reads in the first 12 M log rows; 0
  other sites). Savepoints of the same case: out-of-sector `|CAD|` grows with the serial rank (3.3e-6, 1.2e-5,
  1.6e-5, 2.2e-5, 2.5e-5 over the first recorded tasks of sweep 1) while in-sector values stay ≈ 1.6e-6.
- **Consumed? NOT universally dead [S]** (corrected after the critic review of 2026-12-05, citations re-read in
  the pristine source). On the physical paths of the audited cases the transport routines (`STRSD`
  `swancom5.ftn:3953-3969`, `STRSSI`/`STRSSB`, `STRSDFV`/`SWFLXD`, the SORDUP/S&L matrix routines `4209-4250`,
  `5321-5387`) index sector directions and their ±1 neighbours, all inside `IDDLOW−1 … IDDTOP+1`. But other
  readers of the whole direction range exist:
  - `SWCAP` with currents and `IWCCUR = 1`: `WCCUR(ID,IS) = MAX(CAS(ID,IS,1)/SPCSIG(IS), 0.)` for **all** ID
    (`swancom2.ftn:2596-2601`); the result is added to the matrix only for the bins of the sweep
    (`IDCMIN…IDCMAX`, `2671-2684`, `IWCAP = 7`). The stale read exists, its value is dropped.
  - `SPROSD` with `PNUMS(29) = 1` (limit Cθ in a frequency range) scales `CAD` for **all** ID
    (`swancom5.ftn:1667-1676`): reads and rewrites the leftovers.
  - the `ACTION` test print (`ITEST ≥ 210`, `swancom1.ftn:5498-5508`) writes every `CAS`/`CAD` to PRINT: on
    that path the leftovers ARE output. A port must exclude this test output or route it to the CPU path.
  `CAS`/`CAD` are set to zero when they are allocated (`swancom1.ftn:1385-1386`): the first task of a solve
  reads zeros there, not uninitialised heap. Lane read plus one independent review, not an exhaustive proof:
  the audit cannot see a task's reads of its own writes. Decision L0021: task-local in the port for the physical
  audited paths, conditional on poisoning canaries (out-of-sector values set to a signalling pattern must not
  change any output of the admitted feature set).
- **Schedule consequence [M].** With the `CAD` flows kept, m0-core's checker rejects all 8 audited sweeps of
  `canairy_parent` (e.g. iteration 1 sweep 1: 591 violations = 381 on `CAD` + 210 on `ACTOT`; the generic level
  builder would need 47 168 levels, i.e. serial execution); with the flow edges of Q2 and Q3 omitted
  (`*.quirks.txt`) all 8 are proven on the 483 anti-diagonals (93.5 k grid edges, 1.7 M task-local scratch
  edges, 17.5 k slot-1 edges discharged).
- **Mask.** `pt.prosd.CAS`/`.CAD` outside the task's sector and all slices ≥ 2 (applies to 760/760 such records
  on `canairy_parent`, 74/74 on `haringvliet01`). **Proposal:** the port keeps `CAS`/`CAD` task-local and defined
  only on the sector ± 1; no replication. The conflict checker must not take the `CAD` edges as real
  dependencies (they would serialise every sweep) — they are listed as `HAZARD … shared-flow` in the conflict
  set precisely so that this is a decision, not an accident.

## Behaviour of the permanent-dry slot and the early returns of `SWOMPU` [M]

`swancom1.ftn:3289-3300`; per-visit kinds from the audit (`visit_kinds` in the conflict JSON,
`conflicts.iter<k>.sweep<s>.visits.tsv`), cross-checked against what `KGRPNT` predicts (0 inconsistencies on all
three cases):

| kind | what the visit does | refrac (it 1–2) | haringvliet01 (it 1–3) | canairy_parent (it 1–2) |
|---|---|---|---|---|
| slot1-zero | `KGRPNT = 1`: zeroes `AC2(:,:,1)` and `COMPDA(1,JHS)` again | 0 | 42 540 | 69 992 |
| dry-target-zero | real point with depth ≤ DEPMIN: zeroes its `AC2` and `JHS`, in order | 100 | 1 974 | 416 |
| missing-upwind-return | wet point, `KCGRD(2) ≤ 1` or `KCGRD(3) ≤ 1`: **nothing written**, no work array touched | 0 | 633 | 2 248 |
| no-bin-in-sweep | passes both returns, `SWPSEL` selects nothing (`IDTOT ≤ 0`, sector grids): no grid state written | 10 000 | 0 | 0 |
| computed | reads upwind `AC2`, writes the point | 9 900 | 58 341 | 377 424 |

- Slot 1 is rewritten by every dry visit (WAW among tasks, level-inverted at row wrap): harmless only because
  the value is always zero → matches the design's "immutable zero after verifying entry values".
- Before either return the stencil depths `COMPDA(·,JDP2)` are read, **including slot 1**: slot-1 columns other
  than `JHS` must hold what the host put there.
- 600 of the 1 974 dry-target visits on `haringvliet01` also have a missing upwind neighbour: the zeroing wins
  (first return), as the design states.
- No `AC2` read beyond axis-upwind and no `AC2`/`COMPDA` write at another real point on the three audited cases;
  `COMPDA` columns read at other points: `JDP1`, `JDP2` only.

## Not quirks of SWAN, but traps for comparisons [M]

- **Block output in MATLAB format** stores SWAN's exception value as one specific bit pattern: `SWRMAT` writes
  the integer `NANVAL = 255·2²³+1 = 0x7F800001` (a signalling NaN) where the value equals the exception value of
  the quantity and that value is not 0 (`swanout2.ftn:2909`, `3027-3032`). All 349 353 non-finite values in the
  suite's oracle block output have exactly that pattern [M]. `swgcmp` accepts it only where the **registered
  exception mask** of the observable has a fill (`tests/oracle/exception_masks/<case>.json`, written by
  `oracle/tools/mkexcmask.py` from the pinned serial run; 4 cases, 25 fields): the reference's fill mask must
  equal the registered one and the candidate's must equal the reference's, checked inside the comparison of the
  field (not droppable with `--only`). Any other non-finite, a fill without a registered mask, a mask mismatch
  → FAIL. Limit: the registry states WHERE the oracle has its exception value, not why (dry, outside the grid,
  undefined quantity); a legitimately computed value equal to the exception value is written as a fill by SWAN
  itself.
- **`ref0` cannot run pristine SWAN**: `-fcheck=all` aborts every suite case while reading the input
  (`swanpre1.f:1886`, unallocated `XYTST` — on the three mesh cases `XGRDGL` — passed as actual argument;
  14/14 cases, < 1 s). `chk0` (no pointer
  check) gets further and traps at Q1. The unoptimised twin used for calibration is therefore `o0` (`-O0 -g`).
- **`ref64` cannot write binary block output**: REAL*8 records exceed the direct-access record length
  (`swanout2.f:3028`, "Write exceeds length of DIRECT access record") on the four cases with `.mat` output
  (f32harin, haringvliet01, canairy_parent, canairy_nest); the computation itself completes.
- Formatted outputs carry 4–7 significant digits and hide small differences; state comparisons use savepoints or
  the unformatted hotfile.
- **REAL*8 is not a rounding twin of SWAN** (`tests/tolerances/twin_report.json`): under `ref64`/`inst64` the
  unstructured sweep order itself changes on shoal02 and shoal04 (exported visitation differs → 8 % in m0 after
  two iterations), points with a depth near DEPMIN flip wet/dry on `canairy_parent` (depth differs by up to
  0.017 m; one point has zero energy in one build and 1.1 in the other after iteration 1) and the stop iteration
  flips on haringvliet03 (18 vs 19). Tolerance proposals are therefore calibrated on the REAL*4 twins `o0`
  (bit-identical to `serial` on 8 of 14 cases) and `fma` (-O2 with fused multiply-add) only.
- **`ring` amplifies last-bit noise**: one iteration from a bit-identical start with FMA rounding already gives
  2.9e-3 in m0 and 47 % in single energetic bins (free run: 3.5e-3 / 3.3 % in action); it is a held-out case and
  exceeds the proposed lockstep and free-run tolerances — a per-case decision for the manager, not a reason to
  widen the proposal.
