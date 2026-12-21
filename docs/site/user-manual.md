# SWAN_GPU User Manual

This manual documents day-to-day operation of `swangpu` (the drop-in GPU-accelerated SWAN 41.51 executable), its environment variables, fail-closed feature gate, run records, and output compatibility — structured after the official [SWAN User Manual](https://swanmodel.sourceforge.io/).

---

## 1. Running Drop-In SWAN 41.51 `INPUT` Decks

`swangpu` links SWAN 41.51's complete Fortran front end against `libswg_host.so`. You do **not** need to rewrite your `INPUT` file, bathymetry grids, wind fields, boundary spectra, or output `BLOCK`/`TABLE`/`SPECOUT`/`HOTFILE` commands.

```bash
cd /path/to/your/swan_case
/path/to/swangpu
```

At every `COMPUTE` solve (stationary or time step), SWAN's Fortran front end hands the post-`ERRCHK` normalized state to `libswg` through the `ISO_C_BINDING` bridge (`host/src/swghost.f90` → `src/abi/swg.h`):

1. **Feature Gate Evaluation:** `libswg` checks every reachable option row (`OPTG`, `KSPHER`, `NSTATC`, `PROPSC`, `IWIND`, `IWCAP`, `IQUAD`, `ITRIAD`, `ISURF`, `IBOT`, `VARFR`, `ICUR`, `IDIFFR`, `LSETUP`, `NUMOBS`, `IVEG`, `IMUD`, `IICE`, etc.) and the active slice predicate.
2. **GPU Dispatch (when admitted):** The entire solve executes on the GPU in strict bit-exact FP order. Only the requested final state columns (`AC2`, `COMPDA`) sync back to the host for SWAN's own output writers.
3. **Fail-Closed Fallback or Abort (when refused):** If any option or combination is not `gpu-validated`:
   - With default `SWG_FALLBACK=cpu`, SWAN runs its embedded serial Fortran solver for that solve and continues normally.
   - With `SWG_FALLBACK=none`, `swangpu` aborts immediately with a SWAN terminating error (`status -4`) explaining the exact refused feature row or predicate arm.

---

## 1b. Scaling & Batch Planning Guide {#scaling-batch-planning}

**A GPU is fast when it is full.** One small SWAN run cannot keep thousands of GPU cores busy: the Gauss–Seidel sweeps
expose only a few hundred independent grid points per wavefront. The large speedups come from **giving the GPU more
independent work at once** — larger grids and, above all, **many cases solved in one batch** — until the streaming
multiprocessors are saturated and VRAM is the limit.

Measured `[M]` on a GTX 1080 Ti (`sm_61`, 11 GiB) with `haringvliet01` (full GEN3 physics, `18` iterations); every batch
member is bit-checked against the serial-verified state (receipt `tools/bench_hero_vram.py`):

- **GTX 1080 Ti (`sm_61`) CRC verification:** each batch size is timed over `3` timed repeats (`runs=3`); the per-case CRCs are captured on the **final timed repeat** at each batch size: `907` CRC-verified copies across `2,721` timed solves on `sm_61`, `0` CRC mismatches (peak `96.5×` at `B=396`, receipt sha256 `b6e8837d8919…`).

| B | executor | GPU solve wall | per case | cases / s | speedup vs serial | VRAM (process peak) | CRC = reference |
|---:|---|---:|---:|---:|---:|---:|---:|
| `1` | `graph/hybrid` | `0.92 s` | `918 ms` | `1.09` | **`23.3×`** | `198 MiB` (`1.8 %`) | `1/1` |
| `2` | `graph/hybrid` | `1.04 s` | `521 ms` | `1.92` | **`41.1×`** | `222 MiB` (`2.0 %`) | `2/2` |
| `4` | `graph/hybrid` | `1.61 s` | `402 ms` | `2.49` | **`53.3×`** | `272 MiB` (`2.4 %`) | `4/4` |
| `8` | `graph/hybrid` | `2.32 s` | `290 ms` | `3.44` | **`73.7×`** | `370 MiB` (`3.3 %`) | `8/8` |
| `16` | `graph/hybrid` | `4.23 s` | `264 ms` | `3.79` | **`81.1×`** | `566 MiB` (`5.0 %`) | `16/16` |
| `32` | `graph/hybrid` | `7.54 s` | `236 ms` | `4.24` | **`90.8×`** | `958 MiB` (`8.5 %`) | `32/32` |
| `64` | `graph/hybrid` | `14.53 s` | `227 ms` | `4.41` | **`94.3×`** | `1,742 MiB` (`15.5 %`) | `64/64` |
| `128` | `graph/hybrid` | `28.65 s` | `224 ms` | `4.47` | **`95.7×`** | `3,312 MiB` (`29.4 %`) | `128/128` |
| `256` | `graph/hybrid` | `56.98 s` | `223 ms` | `4.49` | **`96.2×`** | `6,452 MiB` (`57.3 %`) | `256/256` |
| `396` | `graph/hybrid` | `87.87 s` | `222 ms` | `4.51` | **`96.5×`** | `9,884 MiB` (`87.7 %`) | `396/396` |

<sub>Serial reference: pinned pristine SWAN 41.51 (`gfortran -O`, sha256 `bbd804459840…`) on one core of the same host, `21.41 s` per full run (1-min load average `2.0` before / `1.7` after). Peak throughput and VRAM saturation coincide at `B=396` (`87.7 %`; no executor fallback). Receipt sha256 `b6e8837d8919…` (clean source commit `5d4c6b3`, GPU idle under the held lock).</sub>

The same deck on an RTX 5090 (`sm_120`, 32 GB, 170 SMs), checked natively against the serial savepoints:

- **RTX 5090 (`sm_120`) CRC verification:** each batch size is timed over `2` timed repeats (`runs=2`); the per-case CRCs are captured on the **final timed repeat** at each batch size: `3,193` CRC-verified copies across `6,386` timed solves on `sm_120`, `0` CRC mismatches (peak `1079.2×` at `B=1024`, receipt sha256 `c1d7728265d7…`).

Combined over both cards: `4,100` CRC-verified copies across `9,107` timed solves, `0` CRC mismatches.

| B | executor | GPU solve wall | per case | cases / s | speedup vs serial | VRAM (process peak) | CRC = reference |
|---:|---|---:|---:|---:|---:|---:|---:|
| `1` | `graph/hybrid` | `0.51 s` | `508 ms` | `1.97` | **`48.6×`** | `556 MiB` (`1.7 %`) | `1/1` |
| `2` | `graph/hybrid` | `0.42 s` | `209 ms` | `4.78` | **`118.0×`** | `580 MiB` (`1.8 %`) | `2/2` |
| `4` | `graph/hybrid` | `0.47 s` | `118 ms` | `8.45` | **`208.6×`** | `630 MiB` (`1.9 %`) | `4/4` |
| `8` | `graph/hybrid` | `0.88 s` | `109 ms` | `9.14` | **`225.7×`** | `728 MiB` (`2.2 %`) | `8/8` |
| `16` | `graph/hybrid` | `0.98 s` | `61 ms` | `16.38` | **`404.4×`** | `924 MiB` (`2.8 %`) | `16/16` |
| `32` | `graph/hybrid` | `1.26 s` | `39 ms` | `25.48` | **`629.1×`** | `1,316 MiB` (`4.0 %`) | `32/32` |
| `64` | `graph/hybrid` | `2.05 s` | `32 ms` | `31.17` | **`769.6×`** | `2,100 MiB` (`6.4 %`) | `64/64` |
| `128` | `graph/hybrid` | `3.53 s` | `28 ms` | `36.30` | **`896.3×`** | `3,670 MiB` (`11.3 %`) | `128/128` |
| `256` | `graph/hybrid` | `6.35 s` | `25 ms` | `40.30` | **`995.2×`** | `6,810 MiB` (`20.9 %`) | `256/256` |
| `512` | `graph/hybrid` | `11.97 s` | `23 ms` | `42.78` | **`1056.4×`** | `13,086 MiB` (`40.1 %`) | `512/512` |
| `1024` | `graph/hybrid` | `23.43 s` | `23 ms` | `43.70` | **`1079.2×`** | `25,642 MiB` (`78.6 %`) | `1024/1024` |
| `1146` | `queue/cta` | `36.27 s` | `32 ms` | `31.59` | **`780.2×`** | `27,028 MiB` (`82.9 %`) | `1146/1146` |

<sub>Serial reference: pristine SWAN 41.51 built on that host from the same tarball and patches (sha256 `013bcd2ff679…`; a different ELF hash than the pin because of the toolchain prefix, `53/53` outputs byte-identical to the pinned build) on one core, `24.694 s` per full run, timed while the shared host was loaded (1-min load average `21.2` before / `28.2` after on 32 threads), so the `sm_120` speedups may be somewhat higher than against a quiet-host serial run. Last row: `graph/hybrid` was refused at admission (arena `29.48 GB` above its `28.24 GB` budget), `queue/cta` admits the larger batch at lower per-case speed. Receipt sha256 `c1d7728265d7…` (clean source commit `26d7b52`, GPU idle under the held lock; `26d7b52` differs from `5d4c6b3` only in the receipt tool's GPU-process name parsing).</sub>

How to plan a workload:

1. **Batch cases that share a grid.** Forcing, boundary, water-level, bathymetry or friction variants of one basin go into
   one batch (`swg-serve` `run_stage21`/`run_p4`, `FullPhysEngine` for inverse loops). Each case keeps its own state; grid
   tables are shared.
2. **Size the batch from VRAM.** Measure B=1 and B=2 once (VRAM grows linearly per case), then
   `B_max ≈ (0.85 × VRAM_total − fixed) / per_case`. Here: `≈ 24.5 MiB` per case → `B = 396` fills
   `88 %` of an 11 GiB GTX 1080 Ti and `B = 1146` fills `83 %` of a 32 GB RTX 5090.
3. **Expect throughput, not latency.** A batch of `B` takes longer than one case; cases per second rise until the SMs
   saturate (here the gain flattens near `B = 128`). Bigger cards (more SMs) and bigger grids keep scaling further.
4. **Keep one process alive.** A persistent `swg-serve` session amortizes start-up, table builds and file I/O across
   hours/variants; many short CLI runs re-pay them every time.
5. **Small grids saturate early, large grids late.** A `5k`-point basin needs `B ≥ 64` to fill a 28-SM GTX 1080 Ti; a
   `50k`-point basin fills it at a much smaller `B`; a 170-SM RTX 5090 needs roughly 6× more parallel work than the 1080 Ti `[I]`.
6. **Stay fail-closed.** Every member of a batch passes the same admission as a single run: options that are not
   `gpu-validated` fall back to SWAN's Fortran solver (or refuse with `SWG_FALLBACK=none`), never approximated.

## 2. Environment Variables (`SWG_*`)

### Production / Release Variables (`libswg_host.so`)

These variables are honored by release builds of `swangpu`:

| Variable | Values | Default | Behavior |
|---|---|---|---|
| `SWG_FALLBACK` | `cpu` \| `none` | `cpu` | `cpu`: run embedded SWAN 41.51 Fortran solver when a solve is not GPU-admitted. `none`: fail closed with SWAN terminating error (`SWG_ERR_NO_FALLBACK = -4`). |
| `SWG_RUN_RECORD` | `<path>` \| `none` \| `off` | `swg_run.jsonl` | Path to the structured JSON-Lines dispatch audit log written per solve. Set `none` or `off` to disable. |
| `SWG_CAPSULE` | `<prefix>` | *(unset)* | Write binary deterministic dispatch-entry capsules (`<prefix>.0001.swgc`, ...) verified by immediate read-back for replay (`swg-replay`), `swg-serve`, or `FullPhysEngine`. |
| `SWG_CAPSULE_MAX` | integer `>= 0` | `1` | Maximum number of dispatches to dump when `SWG_CAPSULE` is set. |
| `SWG_FAIL_CAPSULE` | `<path>` | *(unset)* | Write a diagnostic capsule if an admitted solve fails or triggers snapshot restore. |
| `SWG_STATE_CRC` | `0` \| `1` | `0` | Compute and log pre/post CRC-32 checksums of mutable `SWG_STATE` arrays in `swg_run.jsonl`. |

### Validation-Build-Only Variables (`val/host/swangpu`, `swg-serve_val`) {#release-vs-validation-builds}

Release binaries (`libswg_host.so`, `swg-serve`) **deliberately ignore** all validation/testing hooks at link time (`src/abi/hooks.h` has zero hook provider in release builds). Validation builds link `src/abi/hooks_validation.cpp` and additionally recognize:

| Variable | Values | Default | Behavior (Validation Builds Only) |
|---|---|---|---|
| `SWG_ADMIT` | `implemented` | *(unset)* | Admit `gpu-implemented` rows (e.g. `ITRIAD=2`, `OPTG=3`, `ICUR=1`, or unsealed CUDA arch builds) for testing. Ignored in release binaries. |
| `SWG_BACKEND` | `cuda` \| `cpu` | *(auto)* | Force single-source `cpu` or `cuda` backend inside `libswg` for cross-backend debugging. |
| `SWG_M1POS_EXECUTOR` | `levels` \| `graph` \| `coop` \| `queue` | *(auto)* | Select GPU DAG executor strategy in M1-POS solves. |
| `SWG_M1POS_MAPPING` | `cta` \| `warp` \| `hybrid` | *(auto)* | Select thread-to-point mapping (`cta`, `warp`, or `hybrid`). |
| `SWG_BRIDGE` | `device` \| `upload` | `device` | Control nonstationary `SNEXTI` device handoff vs forced host re-upload. |
| `SWG_BRIDGE_AUDIT` | `0` \| `1` | `0` | Enable strict audit of nonstationary predecessor token handoffs. |

---

## 3. Reading `PRINT` and `swg_run.jsonl`

### `PRINT` Dispatch Line

Every solve writes **exactly one** line with the prefix ` SWG: ` into SWAN's `PRINT` file:

```text
 SWG: solve backend=cuda reason=all 12 reachable feature rows are gpu-validated
```

When comparing `PRINT` against pristine serial SWAN 41.51, stripping lines matching `^ SWG: ` leaves `PRINT` byte-identical (including iteration accuracy logs, `PRECOR` first-guess tables, and `norm_end`).

### `swg_run.jsonl` Schema

`swg_run.jsonl` contains one `run` header record followed by one `dispatch` record per `COMPUTE` solve:

```json
{"type":"run","record_version":1,"libswg":"00f1302","preset":"cuda","fp_profile":"strict","abi":3}
{"type":"dispatch","n":1,"backend":"cuda","fallback":"none","advance_status":0,"gpu_admitted":true,"reason":"all 12 reachable feature rows are gpu-validated","gate_rows":[{"id":"grid.type","value":"regular","status":"gpu-validated"}],"blockers":[],"options":{...},"epoch":1,"synced_from_host":false,"snapshot_bytes":0,"restored":false,"restore_changed_bytes":0,"test_hooks":[],"scribbled_bytes":0,"state_crc_pre":null,"state_crc_post":null,"capsule":null,"failure_capsule":null,"capsule_id":null,"capsule_readback_entries":0,"capsule_readback_mismatches":0,"admission":"gpu-validated","binary":"release","fp_profile":"strict","snapshot_elided":true,"state_crc_restore":null,"solve":{...},"error":null}
```

Key fields to check in automated pipelines. **Read `advance_status` first, then `backend`:**

- `advance_status` (`src/abi/swg.h`):
  - `0` (`SWG_OK`): the SWAN_GPU core solved the dispatch; `backend` is `"cuda"` or `"cpu"`. It does not mean "converged": the iteration count and per-iteration accuracy are in `solve`.
  - `1` (`SWG_CPU_PATH`): selects SWAN 41.51's embedded serial Fortran fallback (`backend: "fortran"`, `SWG_FALLBACK=cpu`). This is a clean fallback selection, not a convergence failure; the record is appended when the dispatch closes, after the Fortran solver returns; it does not certify that solve or SWAN's later output, so verify run completion from the expected outputs and termination diagnostics (`norm_end`, `PRINT`, `Errfile`).
  - Any negative value (`-1` … `-8`) is an error; treat the dispatch as failed. With `-4` (`SWG_ERR_NO_FALLBACK`, fail-closed refusal or run-time abandonment under `SWG_FALLBACK=none`), no solver completed this dispatch, no Fortran fallback ran, and it produced no scored wave outputs (a device attempt may have occurred before abandonment, and host diagnostics are written; ignore `"backend": "fortran"` on negative status). Other codes: `-1` `SWG_ERR_ARG`, `-2` `SWG_ERR_STATE`, `-3` `SWG_ERR_IO`, `-5` `SWG_ERR_ADMISSION`, `-6` `SWG_ERR_FORMAT`, `-7` `SWG_ERR_INTERNAL`, `-8` `SWG_ERR_BUSY`.
- `backend`: `"cuda"`, `"cpu"`, or `"fortran"`; meaningful only after `advance_status` (ignore `"fortran"` on a negative status — no solver completed the dispatch and no Fortran fallback ran)
- `gpu_admitted`: the feature gate's verdict only. It is `false` when the gate refused the deck. It stays `true` when an admitted device solve was abandoned at run time (for example an obstacle reflection error raised inside the sweep); that record has `advance_status` `1` or `-4` and `"solve": null`, and the cause is in `reason` / `error`.
- `reason`: human-readable admission, refusal or abandonment explanation
- `error`: `null` on success/clean fallback, or error diagnostic string (on an abandoned solve under `SWG_FALLBACK=none`: `"device solve abandoned and fallback=none: "` followed by `reason`)
- `binary` / `admission` / `fp_profile`: `"release"`|`validation`, `"gpu-validated"`|`"gpu-implemented"`, `"strict"`|`"prod"`
- `solve`: structured solver receipt object (iterations, slice, counters) when the core solved the dispatch (`advance_status == 0`), or `null` when refused, fallback or abandoned
- `gate_rows`: exact `(id, value, status)` list evaluated by `src/abi/gate.cpp`
- `blockers`: structural blockers (e.g. distributed MPI host, non-zero dry slot 1)

### `v2.x` / `v3.x` Public Stability Contracts (`swg_run.jsonl` & `swg-serve/1`) {#v2-stability-contracts}

Downstream orchestrators, wrappers, and AI agents may rely on SWAN_GPU's **additive-only `v2.x` / `v3.x` stability contracts** (introduced in `v2.x`, continuing unchanged across `v3.x`), pinned and regression-tested by [`tests/contracts/test_v2_contracts.py`](https://github.com/science-to-gpu/swan_gpu/blob/main/tests/contracts/test_v2_contracts.py) (unit/mutation probes + live release CPU & CUDA binary verification; outcome 4 below: see its note):

- **Additive-only across `v2.x` / `v3.x`:** New fields may be added in minor/patch releases, but pinned keys are **never removed, renamed, or retyped**, and status-code meanings never change.
- **`swg_run.jsonl` pinned outcomes** (read `advance_status` first; `gpu_admitted` then tells a gate refusal from a run-time abandonment):
  1. **Admitted:** `advance_status == 0`, `gpu_admitted == true`, `backend == "cuda"` (or `"cpu"` on CPU build), `admission == "gpu-validated"`, `binary == "release"`, `fp_profile == "strict"`, `error == null`, `solve` object present, `norm_end` written.
  2. **Clean Fortran fallback (`SWG_FALLBACK=cpu`):** `advance_status == 1`, `gpu_admitted == false`, `backend == "fortran"`, `error == null`, non-empty `reason`, `gate_rows` naming the non-validated row(s), byte-identical SWAN outputs.
  3. **Fail-closed refusal (`SWG_FALLBACK=none`):** `advance_status == -4`, `gpu_admitted == false`, non-empty `reason`, no `norm_end`, `0` scored outputs written, `PRINT` carries ` SWG: solve backend=none ...`.
  4. **Admitted, then abandoned at run time:** the gate admitted the deck (`gpu_admitted == true`, every `gate_rows` entry `gpu-validated`), but the device solve was abandoned inside the sweep (for example obstacle reflection `Kt^2 + Kr^2 > 1`, where SWAN writes an error message inside the sweep). The host state is untouched and `"solve": null`, `backend == "fortran"`, non-empty `reason` naming the cause. With `SWG_FALLBACK=cpu`: `advance_status == 1`, `error == null`, and the embedded Fortran solver produces byte-identical SWAN outputs. With `SWG_FALLBACK=none`: `advance_status == -4`, `error == "device solve abandoned and fallback=none: " + reason`, no `norm_end`, `0` scored outputs written, `PRINT` carries ` SWG: solve backend=none reason=device solve abandoned ...`. The status, `gpu_admitted`, `solve`, `error` and output behaviour is measured `[M]` on the release deck `v23_obs_refl_ktkr_gt1` by `tests/s2/test_v23_obs_diffr.py` (both fallback modes). The contract test pins outcome 4 with unit/mutation probes and a live arm on the same deck; that live contract arm is not yet run `[U]`; planned for the next dual-build verification.
- **`swg-serve/1` NDJSON pinned envelope:** Every reply line carries `{"id", "ok", "us", ...}`; core commands (`hello`, `stats`, `load_stage21`, `run_stage21`, `unload_stage21`, `shutdown`) and transactional error/failure envelopes (`error`, `failure{code, advance_status, ...}` with `outputs_written: 0`) are pinned and verified live.

Verify contracts locally at any time:

```bash
python3 -I -B -W error tests/contracts/test_v2_contracts.py --selftest
```

---

## 4. Output Equivalence

Because SWAN 41.51's own output routines (`SWOUTP`, `SWBLKV`, `SWSPEC`, `BACKUP`) run on the bit-exact solved `AC2` and `COMPDA` arrays:

- **MATLAB `.mat` files (`BLOCK ... NOHEAD '*.mat'`):** Byte-identical to serial SWAN 41.51.
- **ASCII tables (`TABLE`, `BLOCK` text):** Byte-identical to serial SWAN 41.51.
- **1-D / 2-D Spectral files (`SPECOUT`, `NESTOUT`):** Byte-identical to serial SWAN 41.51.
- **Hotfiles (`HOTFILE` formatted & `UNFORMATTED`):** Byte-identical and fully interchangeable between `swangpu` and `swan.exe`.
- **`norm_end` & `Errfile`:** Identical SWAN termination semantics.

---

## 5. Diagnostic & Replay Tools

### `swgcmp` — Strict & Tolerance Comparator

Compare any run directory, `.mat`, `.tab`, `.spc`, `.hot`, or savepoint file against serial SWAN 41.51:

```bash
PYTHONPATH=tools python3 -m swgcmp compare \
  /path/to/serial_dir /path/to/gpu_dir \
  --mode strict --out cmp.json
```

Exit code `0` = `PASS`, exit code `1` = `FAIL`.

### `swg-replay` — Standalone Capsule Replay & Divergence Localizer

Capture a capsule from `swangpu` (`SWG_CAPSULE=/tmp/cap swangpu`) and replay it standalone without Fortran:

```bash
./build/cuda/swg-replay --batch /tmp/cap.0001.swgc --backend cuda --json replay.json
./build/cuda/swg-replay --dump-phases /tmp/cap.0001.swgc --out phases.spl --backend cuda
```

### `swg-batch` — Drop-In `swanrun` & Multi-Sea-State Batch Runner (`tools/swg_batch/`)

`tools/swg-batch` *(new in `v2.3.0`; pure Python 3 stdlib)* provides a drop-in SWAN `swanrun` wrapper and a resumable multi-sea-state batch runner for stationary decks:

```bash
# Drop-in swanrun (<casename>.swn -> INPUT -> swangpu -> <casename>.prt / .erf)
./tools/swg-batch swanrun -input mycase --swangpu ./build/cuda/host/swangpu --fallback none --json-receipt run.json

# Multi-sea-state batch run (--cases-dir | --cases-glob | --manifest | --template + --matrix)
./tools/swg-batch run --cases-dir ./sea_states --out-dir ./batch_out --mode auto --resume --swangpu ./build/cuda/host/swangpu

# Bitwise directory comparison & offline self-test
./tools/swg-batch compare ./serial_out ./gpu_out --json cmp.json
./tools/swg-batch selftest
```

- **Execution modes (`--mode auto|serve|cli`):** `--mode cli` runs each case via a bounded `swangpu` worker pool (`--jobs`, default `1`) and emits every SWAN output declared by the deck (`.mat`, `.tab`, `.spc`, `.hot`, `PRINT`). `--mode serve` (and eligible groups under `--mode auto`) keeps one persistent `swg-serve` process alive via `load_stage21`/`run_stage21` and emits the served `BLOCK` `.mat` outputs only (cases that need non-`.mat` outputs such as `.hot`/`.tab`/`.spc` or differ in grid/options run in `cli` mode under `auto` or are refused under `serve`).
- **`SWG_BACKEND` compatibility:** Both `--backend cuda|cpu` and the `SWG_BACKEND` environment variable are forwarded consistently to `swangpu`, `swg-serve --backend <eff>`, and the recorded `--resume` receipt (`backend_effective`).

### Choosing the Right Caller Interface (Decision Guide) {#caller-decision-guide}

| Caller Interface | Stability Tier | Recommended For |
|---|---|---|
| **`swangpu` + `swg_run.jsonl`** | **Public `v2.x` / `v3.x` stable** *(contract-tested)* | Single drop-in SWAN `INPUT` runs, full SWAN output fidelity (`.mat`/`.tab`/`.spc`/`.hot`/`PRINT`), and custom orchestrators reading `swg_run.jsonl`. |
| **`tools/swg-batch`** | **Recommended public batch CLI** *(55/55 unit tests in `tools/swg_batch/test_swg_batch.py`)* | **Recommended** for `.swn` directory sweeps, CSV/JSON manifests, and wave-energy matrices (e.g., automated or AI-agent sweep workflows like `swan-agent`): drop-in `swanrun`, auto-batching onto `swg-serve` or bounded `swangpu` workers, `--resume`, and bitwise `compare`. |
| **`swg-serve` (`swg-serve/1` NDJSON)** | **Public `v2.x` / `v3.x` stable** *(contract-tested)* | Persistent single-grid multi-sea-state & multi-hour operational daemons (`load_stage21`/`run_stage21`, `load_p4`/`run_p4`) avoiding cold-start & grid-table rebuilds across hundreds of hours. |
| **`libswg_adjoint.so` & `swg_batch.AdjointEngine`** | **Frozen C99 ABI v1** *(upgraded in `v3.1.0`, `13` symbols)* | GPU-native reverse-mode adjoint sensitivities (`loss.backward()` w.r.t. 2D bathymetry, friction, uniform & spatial `VARWI` wind, water level, breaking parameters, and boundary spectra, incl. `LTA`/`DCTA` triads) for gradient-based inverse modeling (`mode="discrete"` & `mode="dia_implicit"` with `r=0.50` selective shift and persistent `SwgAdjEngine`). See [Differentiable SWAN](differentiable-swan.md). |
| **`python/swg_batch` & C++ `FullPhysEngine`** | **Operational / internal** *(may evolve with engine)* | Tight in-memory inverse bathymetry/friction optimization (`BatchEngine`, `RoiPlan`, `DeviceArray`, zero-copy DLPack) and operational coastal hourly helper layers; prefer `tools/swg-batch` or `swg-serve/1` when you want a pinned `v2.x` / `v3.x` wire/CLI contract. |

### `swg_viz` — 3D & Game-Engine Visualization Bridge (`SWG-VIZ/1`)

Convert regular, axis-aligned Cartesian SWAN 41.51 or `swangpu` `BLOCK` (`LAYOUT 3`) `.mat` outputs (plus optional `SPECOUT SPEC2D`, `INPUT`, and bathymetry) into strict `SWG-VIZ/1` JSON and north-up 16-bit/8-bit PNG texture packs for Unreal Engine 5, Blender, WebGPU, Unity, and Godot (pure Python 3 stdlib; bundled in tagged `v2.3.0`, originally added post-`v2.2.0`):

```bash
PYTHONPATH=tools python3 -B -m swg_viz export --mat wavefield.mat --input INPUT --out scene.json --textures-dir textures/
PYTHONPATH=tools python3 -B -m swg_viz validate scene.json --textures-dir textures/
```

See [3D Visualization Bridge](3d-visualization.md) for full schema, channel-packing, and shader recipes.

---

## 6. Troubleshooting

| Symptom / Message | Cause | Resolution |
|---|---|---|
| `status -4: no gpu-validated path and fallback=none` | You set `SWG_FALLBACK=none` and the deck uses an option or combination not yet `gpu-validated`. | Read the exact `reason=` string in `PRINT`/`Errfile` or `gate_rows` in `swg_run.jsonl`. Check [Feature Matrix](feature-matrix.md), or remove `SWG_FALLBACK=none` to let SWAN's embedded Fortran solver handle it cleanly. |
| `12 of 12 reachable feature rows are not gpu-validated` on another GPU (e.g. `sm_80`, `sm_86`, `sm_89`, `sm_90`) | Release binary was compiled for a CUDA architecture outside `SWG_VALIDATED_CUDA_ARCHS` (default `"61;120"` in `v3.1.0`) or linked against the parked `prod` DSO (`libswg_host_prod.so`). | Use the strict `swangpu` binary (`libswg_host.so`). On unsealed architectures, verify with `val/host/swangpu` under `SWG_ADMIT=implemented` or pass `-DSWG_VALIDATED_CUDA_ARCHS="61;120;<your_sm>"` after running oracle parity tests on your GPU. |
| `m1pos: LADDS=1 (ADDDIS output) composed with ... has no oracle fixture` | `BLOCK` requested an energy dissipation output (`DISSURF`, `DISBOT`, `DISWCAP`, `DSPR` etc. setting `LADDS=1`) with a physics combination not yet registered in `kLaddsFixtures`. | Remove the unfixtured dissipation output column if not needed, or allow `SWG_FALLBACK=cpu`. |
| `distributed host (reference is the serial build)` | MPI parallel host (`NPROC > 1`) is not admitted by the serial-exact GPU core. | Run single-process `swangpu` (one GPU already outperforms 16-rank CPU MPI by `13.2×` on operational P4). |
| `permanent-dry slot 1 is not all +0 at solve entry` | Non-standard deck modified SWAN's compressed exception slot 1. | Runs safely on embedded Fortran fallback; verify input grid exception handling. |
