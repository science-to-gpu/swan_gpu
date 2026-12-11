# ADR-0003 — Development host, roofline-derived speed gates, portable kernel profiles (design v1.4)

Status: **accepted** 2026-12-05 (manager; owner instructions, ledger L0043/L0044).
`docs/KERNEL_DESIGN.md` v1.2 + ADR-0002 + this ADR = **v1.4**. Where they differ, the newer ADR wins.

## 1. Owner decisions
- All development up to the full-physics version happens on **dev-host** (GTX 1080 Ti, sm_61, 11 GB, 28 SMs,
  48 KiB shared memory per block; Ryzen 5 5500). Speed, memory and start-up are **quantified here**.
- The optimisations must be **fully transferable**, and every advantage of modern cards — in particular the
  faster floating-point variants — must be built into the kernel, not bolted on later.
- Speed gates are set so that they are **theoretically reachable on this system, with no unnecessary slack**:
  as close to the theoretical optimum as possible. A kernel that is not high-performance makes the project
  pointless. No unnecessary cycles; designs that avoid bottlenecks from the start.
- If a test needs an RTX 5090 class card, the manager tells the owner; it is the exception.

## 2. Speed gates = fraction of a measured lower bound (pre-registered before any kernel is scored here)
For every benchmark (case, option set, batch B) the lower bound per iteration on a given card is

    T_opt = max(T_mem, T_arith) + T_dep

- `T_mem = B_min / BW*` — `B_min`: bytes the exact-order algorithm must read and write per iteration when every
  needed word is touched once per use (state updated in a sweep: one read + one write; upwind reads; tables
  that fit in cache/shared memory count once); `BW*`: best sustained device memory bandwidth measured on the card.
- `T_arith = W_min / R*` — `W_min`: minimal FP32 operation count of the oracle's arithmetic per iteration, counted
  from the Fortran source per phase × the oracle's visit census (transcendentals by measured cost class);
  `R*`: best sustained rate measured on the card for that operation mix with all SMs busy. A recurrence inside
  a point (Thomas sweeps in σ or θ) is counted at its serial chain latency per lane.
- `T_dep = D × t_sync*` — `D`: dependency depth per iteration no schedule can remove (levels of the exact-order
  DAG, e.g. 587 at Haringvliet); `t_sync*`: the cheapest measured mechanism on the card that orders two dependent
  groups (on-device hand-off inside a running kernel; a host launch only if nothing cheaper exists).
- Batch: the B cases share `T_dep`; `T_mem` and `T_arith` scale with B.

Hardware constants are measured by microbenchmarks on the card (lane `m0-roof`, minima of repeated runs under
the GPU lock); counts come from the oracle census and the source. The same tool produces the bound for any
other card, so every gate is **an efficiency against the card's own bound** and carries over by construction.

**Gates (replace absolute ms targets; the speed-up floors P1–P3 vs the serial oracle on the same host stay):**
| quantity | committed | stretch |
|---|---|---|
| steady wall per iteration, every slice and full physics, B=1 and B=8 | ≤ 1.5 × T_opt | ≤ 1.2 × T_opt |
| bytes moved per iteration (device counters / static account) | ≤ 1.25 × B_min | ≤ 1.1 × |
| host↔device transfers inside an iteration | convergence record only | — |
| host launches per iteration | reported against `D`; a launch per level is allowed only where the model shows it costs < 10 % of T_opt | — |

P4 (Canairy chain incl. I/O) and S1 are re-registered by the same method (host floor + bound) in the benchmark
manifest before they are scored (lanes `m0-floor`, `m0-roof`); until then the registered numbers stand.
Rules: the model and its constants are reviewed by a critic (Astra) **before** the first kernel time on this
host is compared with it. A correction that lowers `T_opt` (stricter) may be made any time; one that raises it
needs evidence that the bound was unattainable, an independent review and a ledger DECISION. A missed gate is
reported with the term that explains the gap; the number is never relaxed to fit.

Known consequence [M]: on this host a host launch + sync per level costs ≈ 43 µs (probe, B=1), i.e. 587 levels
= 25 ms per Haringvliet iteration before any physics (RTX 5090: 5.3 ms). The launch-per-level reference executor
cannot meet the gate here; ordering dependent levels on the device (audited ready queue / persistent kernel of
lane m1a-exec, ADR-0001) becomes a requirement of lane `m1a-perf`, decided by §4.5 on the real kernel.

## 3. Portability (binding)
1. **No architecture constant in device code.** One device-capability record (architecture, SMs, shared memory
   per block, registers, memory) is read at context creation and selects among ahead-of-time compiled profiles;
   tile sizes and block shapes are template parameters of those profiles, never literals (48 KiB here, 99 KiB on sm_120).
2. **Multi-architecture native build.** `SWG_CUDA_ARCH` may be a list; the objects hold native code per
   architecture and no PTX. The current tree compiles to native sm_120 with this host's toolkit (CUDA 12.9) [M];
   every gate build compile-checks the modern architectures even though only sm_61 runs here.
3. **Modern-card profiles are first-class candidates**, written and bitwise-verified on the cpu backend here:
   large shared-memory tiles, and the floating-point variants of ADR-0002 §4 — `strict` (oracle order, no
   contraction; the bitwise reference) and `prod` (FMA contraction, native math, further fast FP paths the
   hardware offers), each admitted only under pre-registered per-observable tolerances (F1). A profile that
   cannot launch on sm_61 is listed in STATE under "needs an RTX 5090 run"; its §4.5 decision stays provisional.
4. §4.5 selections are **per architecture class**; the dispatcher keeps the winner of each class.
