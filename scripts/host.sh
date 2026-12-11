#!/usr/bin/env bash
# Host configuration — the ONE place for machine-specific settings. Sourced by every build, gate and
# agent script (`source "$ROOT/scripts/host.sh"`). Defaults = host dev-host (ledger L0039); every value can
# be overridden from the environment or from an untracked scripts/host.local.sh (another machine).
#   SWG_DATA      artifacts, evidence, scratch (one sub-directory per lane)
#   SWG_WT        lane worktrees
#   SWG_ENV       toolchain prefix with activate.sh (compilers, CUDA toolkit, cmake, ninja)
#   SWG_CPUS      logical CPUs for this lane's pinned heavy jobs (default: two physical cores + SMT siblings)
#   SWG_CPUS_TIMING  CPUs for timing references: two physical cores of the lane's own set, one thread each
#                    (default 1,2 fits the default set; a lane on 3,4,9,10 exports SWG_CPUS_TIMING=3,4)
#   SWG_CUDA_ARCH compute capability the device code is compiled for, native only (61 = GTX 1080 Ti)
#   SWG_GPU_LOCK_CMD  machine-wide GPU lock wrapper shared with the other projects on the host
_swg_host_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[[ -f "$_swg_host_dir/host.local.sh" ]] && source "$_swg_host_dir/host.local.sh"
export SWG_ROOT_MAIN="${SWG_ROOT_MAIN:-$HOME/src/swan_gpu}"
export SWG_DATA="${SWG_DATA:-$HOME/src/swan_gpu_data}"
export SWG_WT="${SWG_WT:-$HOME/src/swan_gpu_wt}"
export SWG_ENV="${SWG_ENV:-$HOME/src/swan_gpu_env}"
# CPUs (owner L0043: the project may use every core). 6 cores / 12 threads, SMT siblings N and N+6.
# The manager gives each lane its own set (lane contract; `export SWG_CPUS=…` or scripts/host.local.sh).
export SWG_CPUS_ALL="${SWG_CPUS_ALL:-0-11}"
export SWG_CPUS="${SWG_CPUS:-1,2,7,8}"
export SWG_CPUS_TIMING="${SWG_CPUS_TIMING:-1,2}"
export SWG_CUDA_ARCH="${SWG_CUDA_ARCH:-61}"
export SWG_GPU_LOCK_CMD="${SWG_GPU_LOCK_CMD:-}"
# Owner pause (L0043, scripts/agent/pause.sh): while the flag exists nothing of the project may start.
if [[ -e "$SWG_DATA/PAUSE" && "${SWG_PAUSE_OK:-}" != 1 ]]; then
  echo "[swan_gpu] PAUSED by the owner since $(cat "$SWG_DATA/PAUSE" 2>/dev/null) — start nothing until the manager says RESUME" >&2
  if [[ $- == *i* ]]; then return 75; else exit 75; fi
fi
export SWG_DISK_FREE_MIN_GB="${SWG_DISK_FREE_MIN_GB:-150}"   # free space to keep on the file system of SWG_DATA
if [[ -f "$SWG_ENV/activate.sh" ]]; then source "$SWG_ENV/activate.sh"; fi
export CMAKE_CUDA_ARCHITECTURES="${SWG_CUDA_ARCH}-real"
export LC_ALL=C
unset _swg_host_dir
