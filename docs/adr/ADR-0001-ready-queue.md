# ADR-0001 — Ready queue of executor (4): protocol, memory orders, admission proofs

Status: proposed by lane m1a-exec (2026-12-05); amended in the round on dev-host (§8 architecture classes,
§9 preconditions at the backend boundary) · Decides: design §4.5 "Queue admission" · Code:
`src/sched/ready_queue.h` (protocol, single source), `src/sched/dag.{h,cpp}` (conflict DAG + proof),
`src/backend/backend_cuda.cu` (`queue_seed_kernel`, `queue_kernel`), tests in `tests/exec/`.
Labels: [M] measured here, [D] documented by NVIDIA (CUDA Programming Guide 13.x, section given),
[I] inferred (argument in this text).

## 1. Context

Executor (4) runs one sweep in ONE persistent kernel launch: resident workers (a thread block, or a
warp of a block) take ready tasks from a queue; a task becomes ready when the last of its predecessors
in the sweep's conflict DAG has completed. There is no global barrier inside a sweep and independent
cases of a batch overlap freely. The result must be **bitwise** the serial oracle order's result. A
queue that is "almost right" is a silent wrong answer, so the executor is admitted only with every
property below shown, and stays out otherwise (design §4.5).

## 2. Protocol

Graph: per sweep the DAG has one node per task and an edge for **every** RAW, WAR and WAW conflict
pair of the serial order (`dag_from_conflicts`); `check_dag` proves the executor's table against the
conflict set (CSR well-formed, indegrees exact, no conflict pair missing) and the executor refuses a
sweep whose DAG is not proven. The fixed two-successor stencil form is used only where it IS the
conflict DAG (`same_dag`; true for Haringvliet's BSBT sweeps incl. dry holes, false e.g. for SORDUP
depth 2 — then the CSR form is used). A batch of B active cases is B disjoint copies: instance =
case slot × ntasks + task; N = ntasks × active cases.

Shared words (all int32, device global memory, written per sweep by the seed kernel):
`head` tickets handed out · `tail` slots reserved · `slot[N]` ticket → instance, `EMPTY` until
published, append only (one enqueue per instance per sweep: no wrap, no reuse, no ABA) · `indeg[N]`
predecessors not yet arrived · `done` completed instances (evidence) · `error` sticky failure code.

Worker loop (`rq_step`, one shared access per step):

| step | access | memory order | scope |
|---|---|---|---|
| TAKE | `t = fetch_add(head, 1)`; `t ≥ N` → EXIT | relaxed | device |
| POLL | `h = load(slot[t])` — a hint only; `EMPTY` → poll again | relaxed | device |
| ACQUIRE | (hint non-empty) `v = load(slot[t])`; RUN `v` | **acquire** | device |
| — run | leader stores `v` to block shared memory, lane barrier (**broadcast**), all lanes execute the task, lane barrier (**join**) | `__syncthreads` / `__syncwarp` | block |
| ARRIVE | for each successor `s`: `old = fetch_sub(indeg[s], 1)`; `old == 1` → last arrival | **acq_rel** | device |
| RESERVE | (last arrival only) `i = fetch_add(tail, 1)` | relaxed | device |
| PUBLISH | `store(slot[i], s)` | **release** | device |
| DONE | `fetch_add(done, 1)`; back to TAKE | relaxed | device |

Only the worker's leader lane runs protocol steps. Every index read from shared memory is range
checked before use (`slot` value, `tail` reservation, `indeg` underflow); a violation stores a code in
`error` and the sweep fails closed — the host refuses the result (`queue_verify`), nothing is repaired.

## 3. Memory model used

- [D §5.8] CUDA C++ follows the ISO C++ happens-before model extended by thread scopes (block, device,
  system); a data race is undefined behaviour; a device-scope release store followed by an acquire load
  that reads it publishes the plain data written before the store.
- [D §5.4.5.2] The built-ins `__nv_atomic_*` (CUDA ≥ 12.8) take an explicit C++ memory order and a thread
  scope. [D §5.4.5.1] The legacy `atomicAdd` family is relaxed and creates no synchronisation — it is
  **not** used by the protocol (only for counters).
- [D §5.4.4.1/.2] `__syncthreads()` / `__syncwarp()` order memory among the participating threads: the
  call strongly happens before any participant is unblocked.
- [M] nvcc 13.1 and 12.9, sm_120 (and sm_70) emit for the protocol: `atom.add.relaxed.gpu`,
  `atom.add.acq_rel.gpu`, `ld.acquire.gpu`, `st.release.gpu`, `bar.sync` (PTX of the built-ins with
  `__NV_THREAD_SCOPE_DEVICE`). **Architectures before sm_70 have no ordered accesses: see §8.**
- Kernel launches of one stream execute in order; the seed kernel's writes are complete before the
  queue kernel's first instruction (ordinary CUDA stream semantics).

## 4. Properties and why they hold

**P1 — every conflict edge is a happens-before edge (order).** Let p → s be a DAG edge.
(a) every lane of p's worker finishes its reads and writes of task p, then passes the join barrier;
the join strongly happens before the leader continues [D §5.4.4]; (b) the leader then executes
`fetch_sub(indeg[s])`, a release; (c) all modifications of `indeg[s]` are atomic read-modify-writes, each
reading the value its predecessor in the word's modification order wrote and each acq_rel, so every
earlier arrival synchronises with every later one — in particular **every** predecessor of s with the
arrival that reads `old == 1`, the last one; (d) only that worker reserves and then `store(slot[i], s)`
with release; (e) the one worker holding ticket i reads the value with its acquire load, which synchronises
with the store; (f) its leader writes the command word and passes the broadcast barrier before any
lane of the consumer touches task data. By transitivity every access of p by any lane happens before
every access of s by any lane: there is no data race on point state, and s reads exactly the versions
the serial order gives it. Tasks without a path between them share no conflicting access (that is what
"every conflict pair is an edge" means), so their relative order cannot change a byte.

**P2 — reservation ≠ publication.** A ticket holder reads only `slot[ticket]`; the slot holds `EMPTY`
from the seed until the single release store of its publisher. The relaxed poll is a hint whose value is
never used as an instance: the instance comes from the acquire load that follows a non-empty hint
(polling with the acquire load itself measured 16–30 % slower whenever idle workers share an SM with
working ones [M]). A reserved but unpublished slot is
indistinguishable from an unreserved one for the consumer: it polls again.

**P3 — exactly once.** Enqueue: `indeg[s]` starts at the exact indegree and is decremented once per
incoming edge (each predecessor runs once, by induction over the DAG), so exactly one decrement reads
1; only it reserves, and `fetch_add(tail)` hands out distinct slots. Roots are seeded once. Dequeue:
`fetch_add(head)` hands out distinct tickets; a slot is read into execution by its ticket holder only.
Completion: one `done` increment per executed instance. Evidence at sweep end, checked on the device by
the next seed kernel and on the host before the download: `head == N + workers`, `tail == N`,
`done == N`, `error == 0`.

**P4 — termination, empty versus in-flight.** No step decides anything from "the queue looks empty".
A worker stops only when its ticket is ≥ N — then all N tickets are owned by others, a fact that cannot
be invalidated later. A worker with ticket t < N waits for a monotone event that the DAG guarantees:
if every running worker were waiting on tickets ≥ tail while tail < N, then all instances in slots
< tail have completed, hence every instance whose predecessors are all complete has been published,
hence (induction over the DAG) tail = N — contradiction. This holds for any number of workers ≥ 1,
resident or not: blocks beyond the residency limit start late, draw tickets ≥ N and leave. Hardware
fairness of the polling loop is not provable here; a ticket that is not served within `poll_limit`
polls reports `kRqErrStall` and fails the sweep closed.

**P5 — epoch reset.** The seed kernel rewrites every mutable queue word (`head`, `tail`, `done`,
`error`, all `slot`, all `indeg`) before each sweep, for the current active-case count; nothing from
an earlier sweep, iteration or case set is read. Retirement changes only the active-case list (one
upload at an iteration boundary) and N.

**P6 — weak memory.** The model checker explores sequentially consistent interleavings. The protocol
has no decision that correlates two words: every decision reads one word, either through an atomic
read-modify-write (always the latest value of the word) or through a load whose only stale answer is
"not yet" (`slot` is written once per sweep after the seed; `error` goes 0 → code once) and is repeated.
A stale load is therefore equivalent to the same load taken earlier in an interleaving, which the
checker covers; visibility of plain data is P1's chain, not interleaving. [I]

## 5. Evidence (what proves what)

| property | evidence | where |
|---|---|---|
| DAG complete | `check_dag` on every sweep at problem build; dropped-edge mutants (RAW/WAR/WAW) rejected | `tests/exec/test_dag.cpp`, gate `mutant.dag_*` |
| P1–P5, all interleavings | explicit-state model checker running the real `rq_step`: every DAG with ≤ 4 tasks × 1–3 workers × 2 lanes, every 5-task DAG × 2 workers, named shapes (empty, chains, fan-in/out, fixed-form lattices, batch, retirement): 1,266 configurations, 45,385,256 states, 118,640,548 transitions, all invariants hold [M] | `tests/exec/test_queue_model.cpp` |
| checker is not blind | 4 protocol mutants rejected: publish at first arrival (order), reservation = publication (failure code), empty = done (final counts), no lane join (order) [M] | same |
| P1 under a real weak-order implementation | the same `rq_step` with GCC `__atomic_*` on host threads: 480 runs equal serial incl. read producers; ThreadSanitizer clean; all orders weakened to relaxed → ThreadSanitizer reports data races (negative control) [M] | `tests/exec/test_queue_threads.cpp` |
| device behaviour | bytes == launch-per-level == cpu serial for every variant, B=1 and B=8, 20 repeats; read-producer traces equal to the serial audit and to m0-oracle's audited RAW edges; stress under timeout: G=1, residency limit and beyond, delayed arrivals/publications/completions, fan-in/out 60, one-task and empty fronts, retirement; early-publish mutant caught on the device; Compute Sanitizer racecheck/synccheck clean | `scripts/gate_m1a_exec.sh` → `gate.json` |
| boundary (§9) | duplicate / out-of-range active lists refused atomically by every executor at G=1 and concurrent G with bytes == a run without the calls; worker counts up to INT_MAX, 2^32 task instances and damaged tables refused before any allocation; failed first on the unfixed backends [M] | `tests/exec/test_exec_guard.cpp`, gate `guard.*` |
| lowering per architecture (§8) | PTX census of the build's own compile command for the host architecture and for sm_120 [M] | gate `queue.atomics_lowering_per_architecture` |

Numbers of the device evidence: `docs/measurements/M1A_EXEC.md`.

## 6. Limits (stated, not hidden)

- The hardware's implementation of the documented memory orders is trusted, not proven; Compute
  Sanitizer racecheck inspects shared-memory hazards inside a block only, not global memory. The global
  claim rests on §4 plus the model checker, ThreadSanitizer on the same source, and the device traces.
- The read-producer trace instruments the probe's reads (two upwind points). A physics kernel with more
  inputs must extend the audit and the trace before it is admitted on this executor (design §4.1).
- State shared inside a point call (design §4.6) is outside this ADR: the queue preserves order between
  tasks; it does not make shared scratch safe.
- Admission of the executor for product physics additionally needs the independent oracle V2 (§4.5).

## 7. Decision

The protocol above is the only ready-queue the code base may run on the device, and only for sweeps
whose DAG `check_dag` has accepted. Whether executor (4) replaces launch-per-level is a separate,
measured decision (design §4.5 selection rule; `docs/measurements/M1A_EXEC.md`). Status after the
critic review of 2026-12-05: **probe-only, not admitted for product physics** — the protocol and its
boundary are shown on the probe; admission for a physics kernel needs the extended audit/trace of that
kernel and the independent oracle V2 (§6), and promotion needs a controlled series on real kernels
(lane m1a-perf).

## 8. Architecture classes (round on dev-host, GTX 1080 Ti = sm_61)

One source: the protocol's accesses stay the `__nv_atomic_*` built-ins with explicit order and device
scope (`DevAtomics` in `src/backend/backend_cuda.cu`); no architecture literal and no `#if` on the
architecture in device code (ADR-0003 §3.1). What the compiler makes of them differs by class [M, PTX of
nvcc 12.9.86 from the build's own compile command]:

| access (protocol use) | sm_70 and later (sm_120 checked) | before sm_70 (sm_61 checked) |
|---|---|---|
| acq_rel fetch-sub (indegree join), 1 per queue kernel | `atom.add.acq_rel.gpu` | `membar.gl; atom.add.gpu; membar.gl` |
| relaxed fetch-add (tickets, counters), 3 per queue kernel | `atom.add.relaxed.gpu` | `atom.add.gpu` |
| acquire load (published slot), 1 per queue kernel | `ld.acquire.gpu` | `ld.volatile; membar.gl` |
| release store (slot publication), 1 per queue kernel | `st.release.gpu` | `membar.gl; st.volatile` |
| relaxed load / store (poll hint, command words) | `ld.relaxed.gpu` / `st.relaxed.gpu` | `ld.volatile` / `st.volatile` |

Whole translation unit, two queue kernels (cta, warp) [M]: sm_120 2 / 6 / 2 / 2 ordered instructions of the
four kinds and no `membar`; sm_61 8 `atom.add.gpu` and 8 `membar.gl` in the queue kernels and nothing
ordered. (The cooperative executor's `grid.sync` is NVIDIA's cooperative-groups code and is lowered by the
same toolkit per class: `membar.gl` + `atom.add` on sm_61, `ld.acquire.gpu` on sm_120 — 4 further `membar.gl`
and 2 further `ld.acquire` in the unit.)

- Pascal's PTX has no ordered accesses. nvcc says so with diagnostic 20305 ("atomic operations' argument
  of memory order is supported on architecture sm_70 or above. Fall back to use membar"), which
  `-Werror all-warnings` turns into an error; the one file that holds the atomics suppresses exactly this
  diagnostic (`#pragma nv_diag_suppress 20305`) and the gate pins the emitted instructions for the host
  architecture and for sm_120 (`queue.atomics_lowering_per_architecture`): a toolkit that lowered them
  differently fails the gate instead of silently changing the protocol's memory semantics.
- **What is claimed where.** For sm_70+ the argument of §3/§4 applies as written (documented C++ model
  with thread scopes) [D + I]. For the membar class the C++ model is not what the hardware instructions
  are specified in: `membar.gl` makes the thread's earlier memory accesses performed and visible at global
  level before its later ones [D, PTX ISA `membar`], so "plain writes; membar.gl; st.volatile" publishes
  the task's state before the slot and "ld.volatile; membar.gl; plain reads" reads after the slot — the
  same publication pattern, and each ordered RMW is fenced on both sides, i.e. no weaker than `acq_rel` at
  the points the protocol relies on [I]. That is an argument about the compiler's fallback, not a proof:
  on this class the admission evidence is the device evidence of §5 **run on the card itself** — bytes,
  read-producer traces equal to the serial audit, stress with delays at G=1 … beyond residency, and the
  three device protocol mutants, all caught on the GTX 1080 Ti [M, gate on dev-host].
- Cost of the class [M, this card]: the fences are part of every queue step; the per-level ordering cost
  of the queue on a one-task chain is in `docs/measurements/M1A_EXEC.md` §6. A faster Pascal-specific
  protocol is not written: the card is the development host, not the target (ADR-0003).

## 9. Preconditions at the backend boundary (critic review 2026-12-05)

The protocol's proofs assume things the caller could violate; the backends now refuse them before any
state changes (`src/backend/exec_limits.h`, host code, checked 64-bit arithmetic; cpu and cuda alike):

- **Distinct active slots.** Two entries of the active-case list with the same slot are two instances
  of the task graph on one state with no conflict edge between them — outside P1–P5 and outside the
  schedule proof of every executor (at G=1 they silently run twice in sequence; concurrently they race).
  `set_active` validates the whole list (count, range, no duplicate) and only then installs it; a refused
  list leaves the previous one in force. Seeds/case ids may repeat (a mixed batch with the same case
  twice has two different slots); slots may not.
- **Cardinality.** Tickets, slots and counters are `int32`: `instances + workers ≤ INT32_MAX` for the
  queue (the ticket counter runs to instances + one exit ticket per worker), instances, block counts
  (`workers` rounded up to blocks × workers per block), slot counts and every region size are computed in
  checked 64-bit arithmetic and refused with a named reason when they do not fit; the device-side helpers
  that combine such values (`rq_seed_slot`, `rq_final_ok`, the seed kernel's index, the cooperative
  executor's instance loop) compute in 64 bits.
- **Tables.** Level ranges, point indices, serial-rank order inside a level, CSR and fixed successor
  forms, indegrees, the exact root set and acyclicity are validated at create; an unproven DAG never
  reaches the device (unchanged), a damaged table no longer reaches an allocation.
- Debug builds poison (NaN) the slot interior and the shared-memory planes before **every** task inside
  the kernels of every executor, with a witness in the task; this is a debugging aid, not part of the proof.
