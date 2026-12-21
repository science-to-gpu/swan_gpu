# Getting Started

This guide takes you from a fresh Linux workstation with an NVIDIA GPU to a built, bit-exact verified `swangpu` executable in a few minutes.

---

## 1. Prerequisites

| Requirement | Recommended Version | Purpose |
|---|---|---|
| **OS** | Linux x86_64 | Native ELF / CUDA runtime |
| **Fortran compiler** | `gfortran` (GCC 11–16) | Builds pristine SWAN 41.51 oracle & hosted `swangpu` front end |
| **C++ compiler** | `g++` (C++17) | Builds `libswg` CPU backend, tools, and tests |
| **CUDA Toolkit** | CUDA 12.x / 13.x (`nvcc`, `cudart`) | Ahead-of-time native SASS compilation (optional for `--preset cpu`; CUDA 12.8+ required for `sm_120`; CUDA 13 drops `sm_61`) |
| **Build tools** | `cmake >= 3.24`, `ninja`, `make`, `perl`, `patch` | CMake presets & SWAN's upstream `Makefile` |
| **Python 3** | `python3 >= 3.10` (stdlib only for core checks; `numpy` for `swgcmp`) | Verification & comparison tooling |
| **GPU** | NVIDIA CUDA GPU (`sm_61` + `sm_120` validated; other `sm_70`+ architectures supported via validation builds) | GPU execution (`SWG_CUDA_ARCH`) |

---

## 2. Clone & Fetch Pinned Official SWAN 41.51

SWAN_GPU **never vendors** upstream SWAN source code in git. Instead, `scripts/fetch_swan.sh` downloads the official SWAN 41.51 archive, manuals, and official test cases from TU Delft / SourceForge and verifies every archive against [`oracle/SHA256SUMS`](https://github.com/science-to-gpu/swan_gpu/blob/main/oracle/SHA256SUMS):

```bash
git clone https://github.com/science-to-gpu/swan_gpu.git
cd swan_gpu
scripts/fetch_swan.sh
```

Verified pinned tarball checksum:

```text
325c229f3dde0b812db4ec9ae6fa1cd4086d2109562c389576590ce8f94b26bb  swan4151.tar.gz
```

!!! info "Pristine Upstream Source Stays Untouched"
    `external/` is read-only. Both the reference serial oracle (`oracle/build/serial/swan.exe`) and the hosted GPU binary (`swangpu`) are built from fresh copies patched at build time from `oracle/patches/` and `host/patches/`.

---

## 3. Build the Reference Serial Oracle

To verify bit-identity on your own machine, build pristine serial SWAN 41.51 (`gfortran -O`, no FMA contraction):

```bash
scripts/build_oracle.sh serial
```

This completes in ~15 seconds and produces `oracle/build/serial/swan.exe` together with its compiler/checksum fingerprint (`oracle/build/serial/oracle.fingerprint`).

---

## 4. Configure Host Settings & Build `libswg` + `swangpu`

Host-specific defaults live in `scripts/host.sh` and can be overridden via environment variables or an untracked `scripts/host.local.sh` (never committed):

```bash
export SWG_CUDA_ARCH=61        # Examples: 61 (GTX 1080 Ti), 86 (RTX 3090), 89 (RTX 4090), 120 (RTX 5090)
export SWG_CPUS="0-3"          # Optional CPU core pinning for build/test jobs
```

Build the complete CUDA preset (produces `libswg_host.so`, `libswg_adjoint.so`, `swg-serve`, `swg-replay`, `host/swangpu`, and CTest unit suites):

```bash
scripts/build.sh cuda
# Or omit libswg_adjoint.so directly via CMake (scripts/build.sh does not forward custom -D flags):
# cmake --preset cuda -DSWG_BUILD_ADJOINT=OFF && cmake --build --preset cuda
```

Available CMake presets (`CMakePresets.json`):

| Preset | Description | Command |
|---|---|---|
| `cuda` | Release AOT CUDA (`SWG_CUDA_ARCH-real`, strict FP, no FMA, `0`-spill enforced) + CPU fallback | `scripts/build.sh cuda` |
| `cpu` | Release CPU-only backend (no CUDA toolkit required) | `scripts/build.sh cpu --test` |
| `cpu-asan` | RelWithDebInfo CPU build under AddressSanitizer + UBSan (`SWG_DEBUG_CHECKS=ON`) | `scripts/build.sh cpu-asan --test` |
| `debug` | Debug CUDA + CPU with NaN-filled scratch, guard canaries, and forced sync | `scripts/build.sh debug` |

### Validate Your Build with CTest

```bash
ctest --preset cuda --output-on-failure
```

<sub>Note: optional Python harness tests such as `tests/perf/test_cp2_kit.py` require running inside a git checkout (not an extracted bare tarball without `.git`).</sub>

### Build a Relocatable Runtime Bundle (Optional)

Package `bin/swangpu`, `bin/swg-replay`, `lib/libswg_host.so`, and runtime libraries with clean `$ORIGIN/../lib` RUNPATHs (zero hardcoded build-machine paths):

```bash
scripts/install_runtime.sh build/cuda ./dist/swan_gpu
./dist/swan_gpu/bin/swangpu --help 2>/dev/null || true
```

---

## 4b. Reproducible Container Build (`docker/Dockerfile`) {#docker-container-build}

For reproducible, isolated deployments without configuring host toolchains manually, SWAN_GPU ships a multi-stage CUDA container recipe (`docker/Dockerfile` and [`docker/README.md`](https://github.com/science-to-gpu/swan_gpu/blob/main/docker/README.md)) — recipe verified `[M]` by a rootless Podman build (`sm_61`) + CPU-only container smoke; Docker engine and in-container GPU runs are not yet verified `[U]`:

```bash
# Build native SASS for your GPU compute capability (61, 80, 86, 89, 90, 120):
podman build -f docker/Dockerfile --build-arg SWG_CUDA_ARCH=61 -t swan_gpu:sm61 .
# (Docker takes the same arguments; pass SWG_CUDA_ARCH=<arch> for your GPU, e.g., 120 for RTX 5090):
docker build -f docker/Dockerfile --build-arg SWG_CUDA_ARCH=120 -t swan_gpu:sm120 .

# Run drop-in swangpu inside a mounted SWAN case directory (in-container GPU run [U]):
docker run --rm --gpus all -v "$PWD/mycase:/work" -e SWG_FALLBACK=none swan_gpu:sm120 swangpu
# Inspect BUILD_INFO.json (version, arch, compilers, binary SHA-256s):
podman run --rm swan_gpu:sm61
```

Each image packages `/opt/swan_gpu/bin/{swangpu,swg-serve,swg-replay}` (release), `/opt/swan_gpu/val/bin/` (validation builds honoring `SWG_ADMIT=implemented`), `/opt/swan_gpu/oracle/swan.exe` (pristine serial SWAN 41.51 built from the same SHA-256-pinned tarball), `/opt/swan_gpu/tools/` (`swg-batch`, `swg_viz`, `swgcmp`, `swgio`), and `/opt/swan_gpu/BUILD_INFO.json`.

!!! info "Why Untested Prebuilt Multi-Arch Fatbins Are Not Published"
    1. **Upstream GPL-3.0 tarball provenance:** SWAN_GPU does not vendor or redistribute TU Delft's upstream SWAN 41.51 binary/source tarball in git; the container builder uses a pre-staged `external/dl/swan4151.tar.gz` or fetches it directly from the official SWAN site and verifies the pinned SHA-256 in `oracle/SHA256SUMS` before unpacking.
    2. **Strict per-architecture native parity (`SWG_VALIDATED_CUDA_ARCHS="61;120"`):** SWAN_GPU compiles native SASS (`${SWG_CUDA_ARCH}-real`, zero PTX JIT) and never certifies an architecture without native hardware parity proofs. Under the compile-time `SWG_VALIDATED_CUDA_ARCHS` cap, prebuilt fatbins targeting unverified architectures (`sm_80`, `sm_86`, `sm_89`, `sm_90`) would fall back to the embedded Fortran CPU path anyway (or require unreviewed arch sealing). See [`docker/README.md`](https://github.com/science-to-gpu/swan_gpu/blob/main/docker/README.md) for testing and sealing additional architectures on your own GPU.

---

## 5. Run & Verify Your First GPU Simulation

`swangpu` reads the exact same `INPUT` file and writes the exact same SWAN output files (`.mat`, `.tab`, `.spc`, `.hot`, `PRINT`) as official `swan.exe`.

```bash
# Stage the official SWAN 41.51 Haringvliet case in two clean directories
mkdir -p /tmp/swan_quickstart/{serial,gpu}
cp external/testcases/haringvliet/* /tmp/swan_quickstart/serial/
cp external/testcases/haringvliet/* /tmp/swan_quickstart/gpu/

# Run pristine serial SWAN 41.51
(cd /tmp/swan_quickstart/serial && "$PWD/oracle/build/serial/swan.exe")

# Run SWAN_GPU in strict fail-closed GPU mode (SWG_FALLBACK=none refuses CPU fallback)
(cd /tmp/swan_quickstart/gpu && SWG_FALLBACK=none "$PWD/build/cuda/host/swangpu")
```

Inspect the run record and `PRINT` dispatch line:

```bash
grep "SWG:" /tmp/swan_quickstart/gpu/PRINT
cat /tmp/swan_quickstart/gpu/swg_run.jsonl
```

Compare every output file bit-for-bit against the serial oracle using `swgcmp`:

```bash
PYTHONPATH=tools python3 -m swgcmp compare \
  /tmp/swan_quickstart/serial /tmp/swan_quickstart/gpu \
  --mode strict --out /tmp/swan_quickstart/cmp.json
```

When strict parity holds, `swgcmp` exits `0` with `verdict: "PASS"`, `fields_failed: 0`, and `nonfinite: 0`.

!!! note "Running on Other GPUs (e.g. `sm_80`/`sm_89`/`sm_90`) Before Architectural Sealing"
    In `v3.1.0`, release binaries compile with `SWG_VALIDATED_CUDA_ARCHS="61;120"` so only formally sealed architectures admit release GPU solves by default (fail-closed policy). If you compile for another compute capability (such as `sm_89`), see [User Manual — Architecture & Validation Builds](user-manual.md#release-vs-validation-builds) for running validation binaries with `SWG_ADMIT=implemented` or configuring `SWG_VALIDATED_CUDA_ARCHS` after verifying parity on your own oracle.
