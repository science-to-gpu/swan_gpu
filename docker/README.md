# SWAN_GPU container recipe

`docker/Dockerfile` builds SWAN_GPU from source in a CUDA `-devel` image and ships a small CUDA `-runtime` image with:

| Path in the image | What it is |
|---|---|
| `/opt/swan_gpu/bin/swangpu` | **Release** hosted SWAN 41.51 (drop-in for `swan.exe`, strict FP profile, admits `gpu-validated` rows only) |
| `/opt/swan_gpu/bin/swg-serve` | **Release** persistent NDJSON server (`swg-serve/1`) |
| `/opt/swan_gpu/bin/swg-replay` | Capsule replay and divergence localiser |
| `/opt/swan_gpu/val/bin/swangpu`, `/opt/swan_gpu/val/bin/swg-serve` | **Validation** binaries: honour `SWG_ADMIT=implemented` (admit `gpu-implemented` rows) |
| `/opt/swan_gpu/oracle/swan.exe` | Pristine serial SWAN 41.51 built from the same tarball with the same `gfortran` (`-O`), for parity checks |
| `/opt/swan_gpu/tools/` | `swg-batch` (also on `PATH`), `swg_batch`, `swg_viz`, `swgcmp`, `swgio` (Python 3; `swg_batch` / `swg_viz` are standard library only, `swgcmp` / `swgio` need numpy, installed as `python3-numpy`) |
| `/opt/swan_gpu/BUILD_INFO.json` | Version, CUDA architecture, validated architectures, compilers, SHA-256 of every installed binary |

Every installed ELF uses `RUNPATH=$ORIGIN/../lib` (DSOs: `$ORIGIN`); the image runs `share/verify_install.sh` on itself.

## Build

The build context is the repository root. The SWAN 41.51 source is not part of this repository. The builder either uses
a pre-staged `external/dl/swan4151.tar.gz` (run `scripts/fetch_swan.sh` first) or downloads it from the official SWAN site.
In both cases the archive must match the SHA-256 pinned in `oracle/SHA256SUMS`
(`325c229f3dde0b812db4ec9ae6fa1cd4086d2109562c389576590ce8f94b26bb`), or the build stops before anything is unpacked.

One command per GPU generation (`docker` shown; `podman build` takes the same arguments):

```bash
docker build -f docker/Dockerfile --build-arg SWG_CUDA_ARCH=61  -t swan_gpu:sm61  .   # GTX 10xx (Pascal)       validated
docker build -f docker/Dockerfile --build-arg SWG_CUDA_ARCH=80  -t swan_gpu:sm80  .   # A100 (Ampere)           not validated
docker build -f docker/Dockerfile --build-arg SWG_CUDA_ARCH=86  -t swan_gpu:sm86  .   # RTX 30xx, A40 (Ampere)  not validated
docker build -f docker/Dockerfile --build-arg SWG_CUDA_ARCH=89  -t swan_gpu:sm89  .   # RTX 40xx, L4, L40 (Ada) not validated
docker build -f docker/Dockerfile --build-arg SWG_CUDA_ARCH=90  -t swan_gpu:sm90  .   # H100, GH200 (Hopper)    not validated
docker build -f docker/Dockerfile --build-arg SWG_CUDA_ARCH=120 -t swan_gpu:sm120 .   # RTX 50xx (Blackwell)    validated
```

Build arguments:

| Argument | Default | Meaning |
|---|---|---|
| `SWG_CUDA_ARCH` | `61` | The one compute capability the device code is compiled for (native SASS only, no PTX, no run-time JIT). |
| `SWG_VALIDATED_CUDA_ARCHS` | `"61;120"` | Architectures whose strict `gpu-validated` evidence is ratified. See below before changing it. |
| `CUDA_BASE` / `CUDA_RUNTIME_BASE` | `nvidia/cuda:12.9.1-devel-ubuntu24.04` / `nvidia/cuda:12.9.1-runtime-ubuntu24.04` | Toolkit images. CUDA 12.8 or newer is needed for `sm_120`; CUDA 13 can no longer target `sm_61`. |
| `SWG_PRESET` | `cuda` | `cpu` builds the same binaries with the CPU backend only (no GPU needed). |
| `SWG_WITH_ORACLE` | `1` | Also build the pristine serial SWAN 41.51 oracle (`/opt/swan_gpu/oracle/swan.exe`). |
| `SWAN_ALLOW_FETCH` / `SWAN_TARBALL_URL` | `1` / official SWAN download URL | Allow the builder to download the tarball when it is not pre-staged. |
| `SWG_JOBS` | `4` | Parallel compile jobs. |
| `SWG_SOURCE_COMMIT` | `unknown` | Recorded in `BUILD_INFO.json` and the image label, e.g. `--build-arg SWG_SOURCE_COMMIT=$(git rev-parse HEAD)`. The build context excludes `.git`, so the library build ID reads `nogit`. |

## Run

The container needs GPU access from the NVIDIA Container Toolkit (`docker run --gpus all`, or the CDI device
`--device nvidia.com/gpu=all` with `podman`). Mount the case directory that holds SWAN's `INPUT` as `/work`:

```bash
docker run --rm --gpus all -v "$PWD/mycase:/work" swan_gpu:sm120 swangpu
docker run --rm --gpus all -v "$PWD/mycase:/work" -e SWG_FALLBACK=none swan_gpu:sm120 swangpu   # never fall back
docker run --rm -i --gpus all -v /dev/shm:/dev/shm swan_gpu:sm120 swg-serve --backend cuda --allow-root /dev/shm
docker run --rm swan_gpu:sm120                                                                  # prints BUILD_INFO.json
```

After every `swangpu` run, check that the exit code is 0, that `norm_end` exists, that `Errfile` is absent or empty, and that
the `dispatch` records in `swg_run.jsonl` show the `advance_status` and `backend` you expect. A run that fell back to the
CPU writes `backend: "fortran"` and `advance_status: 1`. A run refused under `SWG_FALLBACK=none` writes
`advance_status: -4` plus a `reason`. The schema is in the user manual (`docs/site/user-manual.md`) and is pinned by
`tests/contracts/test_v2_contracts.py`.

## Validated architectures: release vs validation binaries

- **Release** `swangpu` / `swg-serve` run a feature on the GPU only if the feature is `gpu-validated` **and** the
  architecture of the build is listed in `SWG_VALIDATED_CUDA_ARCHS`. On `sm_61` and `sm_120` this covers the documented
  `gpu-validated` rows.
- A release image built for **any other architecture** (`sm_80`, `sm_86`, `sm_89`, `sm_90`, ...) caps every row at
  `gpu-implemented`. The binary is honest about it: every solve runs SWAN 41.51's embedded Fortran solver
  (`SWG_FALLBACK=cpu`, the default) or fails closed with status `-4` (`SWG_FALLBACK=none`). It never computes on an
  unverified GPU path.
- The **validation** binaries in `/opt/swan_gpu/val/bin/` admit `gpu-implemented` rows and unsealed architectures when you
  set `SWG_ADMIT=implemented`. Use them to measure parity on your GPU, not for production results:

```bash
docker run --rm --gpus all -v "$PWD/mycase:/work" swan_gpu:sm89 bash -c '
  set -e; mkdir -p /tmp/ref /tmp/gpu; cp -r /work/. /tmp/ref; cp -r /work/. /tmp/gpu
  (cd /tmp/ref && /opt/swan_gpu/oracle/swan.exe)
  (cd /tmp/gpu && SWG_ADMIT=implemented SWG_FALLBACK=none /opt/swan_gpu/val/bin/swangpu)
  PYTHONPATH=/opt/swan_gpu/tools python3 -B -m swgcmp compare /tmp/ref /tmp/gpu --mode strict --out /work/parity.json'
```

`swgcmp` exits 0 only on `PASS`. Also read `parity.json` (`fields_failed == 0`, nothing missing or extra) and check the
validation run's `swg_run.jsonl`: `backend` must be `"cuda"` with `advance_status == 0`, otherwise the deck did not run on
the GPU and the comparison proves nothing about it.

**Before you add an architecture to `SWG_VALIDATED_CUDA_ARCHS`, verify native oracle parity on that GPU.** Run the
validation binaries on your decks and on the project's oracle fixtures, and require 0 bit differences against the
pristine serial oracle (every output file byte-identical, `PRINT` identical except its start-time line and the
` SWG: ` dispatch lines). Only then rebuild with `--build-arg SWG_VALIDATED_CUDA_ARCHS="61;120;89"` (for example).
Extending the list without that evidence switches off the fail-closed guard for the new architecture.

The image's oracle is built with the image's own `gfortran` (Ubuntu GCC 14.2), the same compiler that builds the image's
Fortran front end. It is **not** bit-identical to the project's pinned reference build (conda-forge GCC 14.3, the one the
published fidelity results are measured against): on the `m5_xnl_crown_precor` fixture its `.spc` and `.tab` outputs
match the pinned reference hashes but its `.mat` and hotfile do not. Inside the image, parity therefore means parity
against the image's own oracle (the image's release `swangpu` matched it byte for byte on that fixture when it ran the
embedded Fortran path). To compare against the published reference results, build the pinned toolchain.

## What the recipe does not do

- It does not publish images. Build them yourself from a tagged source tree.
- It does not change any feature's status. `features.yaml` and the release gate decide what a release binary admits.
- It does not make an unvalidated architecture validated. Only native parity evidence on that GPU can do that.
