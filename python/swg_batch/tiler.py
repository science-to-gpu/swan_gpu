"""VRAM auto-tiling for resident inverse batches, pinned to the 5 Tenerife m2-inverse profiles
(docs/CANAIRY_WAVES_HANDOFF.md §5, L0119).  The arithmetic is the C library's (swg_roi_plan_tiling); this module
holds the profiles and the explicit per-case byte model.  Model terms are named; nothing is guessed silently:

  per case = AC2 (npoint*MDC*MSC*4) [x2 with a resident AC1] + ncols*npoint*4 + ROI outputs
             + (G = B) dispersion tables 3*npoint*MSC*4 + triad table triad_bins_factor*AC2 + per_case_extra
  shared   = shared_bytes + reserve_bytes (+ the tables once when G = 1)
"""
import ctypes as C

import numpy as np

from . import _capi as A

# name: (nx, ny, N_roi, n_sparse); all CIRCLE 36 0.04 0.5 30 -> MDC 36, MSC 31
PROFILES = {
    "FIX-WD-5": (80, 64, 256, 8),
    "TNF-MART-5": (204, 223, 2048, 16),
    "TNF-LASA-5": (221, 377, 4096, 32),
    "TNF-MEDA-10": (351, 350, 8192, 32),
    "TNF-PORI-10": (350, 361, 4096, 16),
}
MDC, MSC = 36, 31


def model(profile, *, ac1_resident=False, ncols=8, per_case_tables=True, triad_bins_factor=0.0, nqty=10,
          per_case_extra_bytes=4096, shared_bytes=64 << 20, reserve_bytes=512 << 20, npoint=None):
    nx, ny, nroi, nsp = PROFILES[profile]
    m = A.TileModel()
    m.abi_version = A.ABI_VERSION
    m.npoint = nx * ny if npoint is None else int(npoint)  # upper bound: every node active
    m.mdc, m.msc = MDC, MSC
    m.ac1_resident, m.ncols, m.per_case_tables = int(ac1_resident), int(ncols), int(per_case_tables)
    m.triad_bins_factor = float(triad_bins_factor)
    m.n_roi, m.nqty, m.n_sparse = nroi, int(nqty), nsp
    m.per_case_extra_bytes, m.shared_bytes, m.reserve_bytes = int(per_case_extra_bytes), int(shared_bytes), int(reserve_bytes)
    return m


def plan(m, batch, budget_bytes, max_tiles=4096):
    """-> (dict of TilePlan fields, list of tile sizes).  Raises SwgRoiError when not even one case fits."""
    tiles = np.zeros(max_tiles, np.int32)
    tp = A.TilePlan()
    st = A.lib().swg_roi_plan_tiling(C.byref(m), int(batch), int(budget_bytes), int(max_tiles), tiles.ctypes.data,
                                     C.byref(tp))
    if st != A.OK:
        raise A.SwgRoiError(st, f"swg_roi_plan_tiling(B={batch}, budget={budget_bytes})")
    d = {f: getattr(tp, f) for f, _ in A.TilePlan._fields_}
    return d, [int(t) for t in tiles[:tp.ntiles]]


def device_budget(reserve_bytes=0):
    """(free - reserve, total) bytes of the current CUDA device."""
    b, t = C.c_int64(), C.c_int64()
    A.check(A.lib().swg_roi_device_budget(int(reserve_bytes), C.byref(b), C.byref(t)), "swg_roi_device_budget")
    return b.value, t.value
