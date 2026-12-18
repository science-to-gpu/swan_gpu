# syntax=docker/dockerfile:1.7
# SWAN_GPU reproducible container recipe (multi-stage, multi-arch). Build context = the repository root:
#
#   docker build -f docker/Dockerfile --build-arg SWG_CUDA_ARCH=89 -t swan_gpu:sm89 .
#   podman build -f docker/Dockerfile --build-arg SWG_CUDA_ARCH=120 -t swan_gpu:sm120 .
#
# Stages:
#   builder  CUDA devel image + gcc/g++/gfortran 14 + CMake + Ninja + Python 3. Verifies the pristine TU Delft SWAN 41.51
#            tarball against oracle/SHA256SUMS (fail closed), builds the RELEASE binaries (host/swangpu, swg-serve, strict
#            libswg_host.so) and the VALIDATION binaries (val/host/swangpu, swg-serve_val), optionally the pristine serial
#            SWAN 41.51 oracle (same gfortran, flags -O), and installs a relocatable tree (RUNPATH $ORIGIN/../lib).
#   runtime  CUDA runtime image + libgfortran5 + Python 3 (+ numpy for swgcmp / swgio) + binutils (verify_install) with /opt/swan_gpu/{bin,lib,val,oracle,tools}.
#
# SWG_VALIDATED_CUDA_ARCHS lists the CUDA architectures whose strict gpu-validated evidence is ratified ("61;120" for
# GTX 1080 Ti sm_61 and RTX 5090 sm_120). A release build for any other SWG_CUDA_ARCH admits NO gpu-validated row: every
# solve fails closed (SWG_FALLBACK=none, status -4) or runs SWAN 41.51's embedded Fortran solver (SWG_FALLBACK=cpu).
# WARNING: add an architecture to SWG_VALIDATED_CUDA_ARCHS ONLY after native oracle parity (0 bit differences against
# the pristine serial SWAN 41.51 oracle on that GPU) was verified with the validation binaries; see docker/README.md.
#
# The SWAN 41.51 source is never part of this repository: either pre-stage it as external/dl/swan4151.tar.gz in the build
# context (scripts/fetch_swan.sh) or let the builder fetch SWAN_TARBALL_URL (SWAN_ALLOW_FETCH=1). Both paths are verified
# against the pinned SHA-256 in oracle/SHA256SUMS before anything is extracted.

ARG CUDA_BASE=nvidia/cuda:12.9.1-devel-ubuntu24.04
ARG CUDA_RUNTIME_BASE=nvidia/cuda:12.9.1-runtime-ubuntu24.04

# ------------------------------------------------------------------------------------------------------------- builder
FROM ${CUDA_BASE} AS builder
ARG SWG_CUDA_ARCH=61
ARG SWG_VALIDATED_CUDA_ARCHS="61;120"
ARG SWG_PRESET=cuda
ARG SWG_WITH_ORACLE=1
ARG SWG_JOBS=4
ARG SWAN_ALLOW_FETCH=1
ARG SWAN_TARBALL_URL=https://swanmodel.sourceforge.io/download/zip/swan4151.tar.gz
ARG SWAN_TARBALL_SHA256=325c229f3dde0b812db4ec9ae6fa1cd4086d2109562c389576590ce8f94b26bb
ARG SWG_SOURCE_COMMIT=unknown
ENV DEBIAN_FRONTEND=noninteractive \
    LC_ALL=C \
    PYTHONDONTWRITEBYTECODE=1
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      gcc-14 g++-14 gfortran-14 make perl patch cmake ninja-build python3 python3-numpy curl ca-certificates patchelf binutils file \
 && rm -rf /var/lib/apt/lists/* \
 && for t in gcc g++ gfortran cpp; do ln -sf "/usr/bin/$t-14" "/usr/local/bin/$t"; done
WORKDIR /opt/swan_gpu/src
COPY . /opt/swan_gpu/src/
RUN bash /opt/swan_gpu/src/docker/build_in_container.sh

# ------------------------------------------------------------------------------------------------------------- runtime
FROM ${CUDA_RUNTIME_BASE} AS runtime
ARG SWG_CUDA_ARCH=61
ARG SWG_VALIDATED_CUDA_ARCHS="61;120"
ARG SWG_SOURCE_COMMIT=unknown
LABEL org.opencontainers.image.title="SWAN_GPU" \
      org.opencontainers.image.description="GPU port of SWAN 41.51 (strict release + validation binaries)" \
      org.opencontainers.image.licenses="GPL-3.0-or-later" \
      org.opencontainers.image.revision="${SWG_SOURCE_COMMIT}" \
      io.swan_gpu.cuda_arch="${SWG_CUDA_ARCH}" \
      io.swan_gpu.validated_cuda_archs="${SWG_VALIDATED_CUDA_ARCHS}"
ENV DEBIAN_FRONTEND=noninteractive \
    LC_ALL=C \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH=/opt/swan_gpu/bin:${PATH}
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgfortran5 python3 python3-numpy binutils \
 && rm -rf /var/lib/apt/lists/*
COPY --from=builder /opt/swan_gpu/install/ /opt/swan_gpu/
RUN bash /opt/swan_gpu/share/verify_install.sh /opt/swan_gpu
WORKDIR /work
CMD ["cat", "/opt/swan_gpu/BUILD_INFO.json"]
