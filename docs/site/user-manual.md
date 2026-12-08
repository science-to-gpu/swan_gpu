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
| `SWG_ADMIT` | `implemented` | *(unset)* | Admit `gpu-implemented` rows (e.g. `IBOT=2/3`, `VARFR=1`, or unsealed CUDA arch builds) for testing. Ignored in release binaries. |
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

Key fields to check in automated pipelines:

- `backend`: `"cuda"`, `"cpu"`, or `"fortran"` (fallback ran)
- `gpu_admitted`: `true` or `false`
- `advance_status`: `0` (`SWG_OK`), `1` (`SWG_CPU_PATH` fallback), or negative error code (`-4` = `SWG_ERR_NO_FALLBACK`, `-5` = `SWG_ERR_ADMISSION`, `-8` = `SWG_ERR_BUSY`)
- `reason`: human-readable admission or refusal explanation
- `gate_rows`: exact `(id, value, status)` list evaluated by `src/abi/gate.cpp`
- `blockers`: structural blockers (e.g. distributed MPI host, non-zero dry slot 1)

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

---

## 6. Troubleshooting

| Symptom / Message | Cause | Resolution |
|---|---|---|
| `status -4: no gpu-validated path and fallback=none` | You set `SWG_FALLBACK=none` and the deck uses an option or combination not yet `gpu-validated`. | Read the exact `reason=` string in `PRINT`/`Errfile` or `gate_rows` in `swg_run.jsonl`. Check [Feature Matrix](feature-matrix.md), or remove `SWG_FALLBACK=none` to let SWAN's embedded Fortran solver handle it cleanly. |
| `12 of 12 reachable feature rows are not gpu-validated` on a newer GPU (`sm_80`–`sm_120`) | Release binary was compiled for a CUDA architecture outside `SWG_VALIDATED_CUDA_ARCHS` (default `"61"` in `v1.0.0`) or linked against the parked `prod` DSO (`libswg_host_prod.so`). | Use the strict `swangpu` binary (`libswg_host.so`). On unsealed architectures, verify with `val/host/swangpu` under `SWG_ADMIT=implemented` or pass `-DSWG_VALIDATED_CUDA_ARCHS="61;<your_sm>"` after running oracle parity tests on your GPU. |
| `m1pos: LADDS=1 (ADDDIS output) composed with ... has no oracle fixture` | `BLOCK` requested an energy dissipation output (`DISSURF`, `DISBOT`, `DISWCAP`, `DSPR` etc. setting `LADDS=1`) with a physics combination not yet registered in `kLaddsFixtures`. | Remove the unfixtured dissipation output column if not needed, or allow `SWG_FALLBACK=cpu`. |
| `distributed host (reference is the serial build)` | MPI parallel host (`NPROC > 1`) is not admitted by the serial-exact GPU core. | Run single-process `swangpu` (one GPU already outperforms 16-rank CPU MPI by `13.2×` on operational P4). |
| `permanent-dry slot 1 is not all +0 at solve entry` | Non-standard deck modified SWAN's compressed exception slot 1. | Runs safely on embedded Fortran fallback; verify input grid exception handling. |
