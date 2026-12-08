"""ctypes binding of the C ABI in src/roi/roi_capi.h (libswg_roi.so).  Pure ctypes; no compiler, no CUDA Python.

The library is located by $SWG_ROI_LIB, else build/cuda/libswg_roi.so, else build/cpu/libswg_roi.so of the
checkout this package lives in.  Every struct below mirrors the C header field by field; `abi_version` is checked
at load time against SWG_ROI_ABI_VERSION.
"""
import ctypes as C
import os

ABI_VERSION = 1

# status codes
OK, E_ARG, E_UNSUPPORTED, E_RANGE, E_DUPLICATE, E_COLUMN, E_NOBACKEND, E_DEVICE, E_VRAM, E_ABI = 0, -1, -2, -3, -4, -5, -6, -7, -8, -9
BACKEND_CPU, BACKEND_CUDA = 0, 1
LAYOUT_DIR_FAST, LAYOUT_FREQ_FAST = 0, 1
COPY_H2D, COPY_D2H, COPY_D2D = 0, 1, 2

QTY = {"HS": 0, "TM01": 1, "RTP": 2, "TPS": 3, "DIR": 4, "DSPR": 5, "QB": 6, "DISSURF": 7, "UBOT": 8, "PDIR": 9,
       "DEP": 10, "URMS": 11}
NQTY = 12
CANONICAL9 = ["HS", "TM01", "RTP", "TPS", "DIR", "DSPR", "QB", "DISSURF", "UBOT"]

W_WET, W_TPS_FIT, W_TPS_FIT_FLAT, W_TPS_FIRST, W_TPS_LAST, W_CALM, W_ATAN2_SLOW, W_ATAN2_UNDECIDED, W_DIR_WRAP = (
    1 << i for i in range(9))


class SwgRoiError(RuntimeError):
    def __init__(self, status, msg):
        super().__init__(f"{msg} [{status}]")
        self.status = status


class Grid(C.Structure):
    _fields_ = [("abi_version", C.c_int32), ("mxc", C.c_int32), ("myc", C.c_int32), ("mcgrd", C.c_int32),
                ("mdc", C.c_int32), ("msc", C.c_int32), ("kgrpnt", C.c_void_p), ("spcsig", C.c_void_p),
                ("spcdir", C.c_void_p)]


class SwanParams(C.Structure):
    _fields_ = [("abi_version", C.c_int32), ("ddir", C.c_float), ("frintf", C.c_float), ("frinth", C.c_float),
                ("pwtail1", C.c_float), ("pi", C.c_float), ("dnorth", C.c_float), ("alcq", C.c_float),
                ("depmin", C.c_float), ("rho", C.c_float), ("grav", C.c_float), ("bnaut", C.c_int32),
                ("inrhog", C.c_int32), ("ovexcv", C.c_float * NQTY), ("optg", C.c_int32), ("oned", C.c_int32),
                ("kreptx", C.c_int32), ("icur", C.c_int32), ("iqcm", C.c_int32), ("outpar_window", C.c_int32)]


class Selection(C.Structure):
    _fields_ = [("abi_version", C.c_int32), ("capacity", C.c_int32), ("n_roi", C.c_int32), ("roi_node", C.c_void_p),
                ("nqty", C.c_int32), ("qty", C.c_void_p), ("n_sparse", C.c_int32), ("sparse_roi", C.c_void_p),
                ("spec_layout", C.c_int32), ("want_wet_mask", C.c_int32), ("want_witness", C.c_int32)]


class State(C.Structure):
    _fields_ = [("abi_version", C.c_int32), ("ac2", C.c_void_p), ("ac2_slot_stride", C.c_int64),
                ("ac2_point_stride", C.c_int64), ("ac2_layout", C.c_int32), ("dep2", C.c_void_p), ("qb", C.c_void_p),
                ("dsxs", C.c_void_p), ("ubot", C.c_void_p), ("col_slot_stride", C.c_int64)]


class PeakWitness(C.Structure):
    _fields_ = [("isigm", C.c_int32), ("idirm", C.c_int32), ("flags", C.c_int32), ("etd_max", C.c_float),
                ("etd_second", C.c_float), ("tps_e1", C.c_float), ("tps_e2", C.c_float), ("tps_e3", C.c_float),
                ("tps_a", C.c_float), ("etf_max", C.c_float), ("etf_second", C.c_float)]


class Outputs(C.Structure):
    _fields_ = [("values", C.c_void_p), ("wet_mask", C.c_void_p), ("witness", C.c_void_p), ("ac2_sparse", C.c_void_p)]


class Sizes(C.Structure):
    _fields_ = [("values_bytes", C.c_int64), ("wet_mask_bytes", C.c_int64), ("witness_bytes", C.c_int64),
                ("ac2_sparse_bytes", C.c_int64), ("total_bytes", C.c_int64), ("state_bytes_read", C.c_int64)]


class Counters(C.Structure):
    _fields_ = [("extractions", C.c_uint64), ("tasks", C.c_uint64), ("wet", C.c_uint64), ("atan2_slow", C.c_uint64),
                ("atan2_undecided", C.c_uint64)]


class TileModel(C.Structure):
    _fields_ = [("abi_version", C.c_int32), ("npoint", C.c_int64), ("mdc", C.c_int32), ("msc", C.c_int32),
                ("ac1_resident", C.c_int32), ("ncols", C.c_int32), ("per_case_tables", C.c_int32),
                ("triad_bins_factor", C.c_double), ("n_roi", C.c_int32), ("nqty", C.c_int32), ("n_sparse", C.c_int32),
                ("per_case_extra_bytes", C.c_int64), ("shared_bytes", C.c_int64), ("reserve_bytes", C.c_int64)]


class TilePlan(C.Structure):
    _fields_ = [("bytes_per_case", C.c_int64), ("bytes_ac2_per_case", C.c_int64), ("bytes_tables", C.c_int64),
                ("bytes_shared", C.c_int64), ("budget_bytes", C.c_int64), ("max_resident", C.c_int32),
                ("ntiles", C.c_int32), ("tile_max", C.c_int32), ("peak_bytes", C.c_int64)]


class InverseConfig(C.Structure):
    _fields_ = [("abi_version", C.c_int32), ("alpc_deg", C.c_double), ("numobs", C.c_int32), ("lsetup", C.c_int32),
                ("icur", C.c_int32), ("optg", C.c_int32), ("oned", C.c_int32), ("kreptx", C.c_int32),
                ("kspher", C.c_int32), ("nstatc", C.c_int32), ("iqcm", C.c_int32), ("idiffr", C.c_int32)]


class Receipt(C.Structure):
    _fields_ = [("abi_version", C.c_int32), ("slot", C.c_int32), ("logical_id", C.c_int32), ("status", C.c_int32),
                ("iterations", C.c_int32), ("mxitst", C.c_int32), ("stopc_kind", C.c_int32), ("accur_last", C.c_float),
                ("dabs", C.c_float), ("drel", C.c_float), ("curvat", C.c_float), ("npnts", C.c_float),
                ("dtabs", C.c_float), ("curvt", C.c_float), ("alfa", C.c_float), ("limiter", C.c_float),
                ("fp_profile", C.c_int32), ("init_mode", C.c_int32), ("build_id", C.c_char * 48)]


class NestBndDesc(C.Structure):
    _fields_ = [("abi_version", C.c_int32), ("n_bpts", C.c_int32), ("mdc", C.c_int32), ("msc", C.c_int32),
                ("layout", C.c_int32), ("quantity", C.c_int32), ("spectra", C.c_void_p), ("xp", C.c_void_p),
                ("yp", C.c_void_p), ("spcsig", C.c_void_p), ("spcdir", C.c_void_p), ("time_s", C.c_double)]


class BottomCoefMap(C.Structure):
    _fields_ = [("abi_version", C.c_int32), ("kind", C.c_int32), ("npoint", C.c_int64), ("coef", C.c_void_p)]


P = C.POINTER
_SIGS = {
    "swg_roi_default_params": (None, [P(SwanParams)]),
    "swg_roi_abi_version": (C.c_int32, []),
    "swg_roi_have_cuda": (C.c_int32, []),
    "swg_roi_status_str": (C.c_char_p, [C.c_int32]),
    "swg_roi_last_error": (C.c_char_p, [C.c_void_p]),
    "swg_roi_plan_create": (C.c_int32, [C.c_int32, P(Grid), P(SwanParams), P(Selection), P(C.c_void_p)]),
    "swg_roi_plan_destroy": (None, [C.c_void_p]),
    "swg_roi_plan_sizes": (C.c_int32, [C.c_void_p, C.c_int32, P(Sizes)]),
    "swg_roi_plan_outputs": (C.c_int32, [C.c_void_p, P(Outputs)]),
    "swg_roi_extract": (C.c_int32, [C.c_void_p, P(State), C.c_void_p, C.c_int32, P(Outputs), C.c_void_p]),
    "swg_roi_download": (C.c_int32, [C.c_void_p, P(Outputs), C.c_int32, P(Outputs), C.c_void_p]),
    "swg_roi_plan_synchronize": (C.c_int32, [C.c_void_p, C.c_int32, P(C.c_int32)]),
    "swg_roi_plan_stream_wait": (C.c_int32, [C.c_void_p, C.c_void_p]),
    "swg_roi_counters": (C.c_int32, [C.c_void_p, P(Counters)]),
    "swg_roi_plan_tiling": (C.c_int32, [P(TileModel), C.c_int32, C.c_int64, C.c_int32, C.c_void_p, P(TilePlan)]),
    "swg_roi_device_budget": (C.c_int32, [C.c_int64, P(C.c_int64), P(C.c_int64)]),
    "swg_roi_dev_alloc": (C.c_int32, [C.c_int64, P(C.c_void_p)]),
    "swg_roi_dev_free": (C.c_int32, [C.c_void_p]),
    "swg_roi_dev_copy": (C.c_int32, [C.c_void_p, C.c_void_p, C.c_int64, C.c_int32]),
    "swg_roi_dev_copy_async": (C.c_int32, [C.c_void_p, C.c_void_p, C.c_int64, C.c_int32, C.c_void_p]),
    "swg_roi_dev_stream_create": (C.c_int32, [P(C.c_void_p)]),
    "swg_roi_dev_stream_destroy": (C.c_int32, [C.c_void_p]),
    "swg_roi_dev_stream_synchronize": (C.c_int32, [C.c_void_p]),
    "swg_roi_dev_stream_order": (C.c_int32, [C.c_void_p, C.c_void_p]),
    "swg_inverse_default_config": (None, [P(InverseConfig)]),
    "swg_inverse_validate_config": (C.c_int32, [P(InverseConfig), C.c_char_p, C.c_int32]),
    "swg_receipt_from_pnums": (C.c_int32, [C.c_void_p, C.c_int32, C.c_int32, C.c_int32, C.c_float, C.c_int32,
                                           P(Receipt)]),
    "swg_nestbnd_validate": (C.c_int32, [P(NestBndDesc), C.c_void_p, C.c_void_p, C.c_char_p, C.c_int32]),
    "swg_bottom_coef_validate": (C.c_int32, [P(BottomCoefMap), C.c_char_p, C.c_int32]),
}

_lib = None


def _candidates():
    env = os.environ.get("SWG_ROI_LIB")
    if env:
        return [env]
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    return [os.path.join(root, "build", p, "libswg_roi.so") for p in ("cuda", "cpu")]


def lib():
    """The loaded library (ctypes.CDLL) with every signature declared; loaded once."""
    global _lib
    if _lib is not None:
        return _lib
    for path in _candidates():
        if os.path.exists(path):
            L = C.CDLL(path)
            for name, (res, args) in _SIGS.items():
                f = getattr(L, name)
                f.restype, f.argtypes = res, args
            if L.swg_roi_abi_version() != ABI_VERSION:
                raise SwgRoiError(E_ABI, f"{path}: ABI {L.swg_roi_abi_version()} != {ABI_VERSION}")
            L.path = path
            _lib = L
            return L
    raise FileNotFoundError(f"libswg_roi.so not found (tried {_candidates()}; set SWG_ROI_LIB)")


def check(status, what, plan=None):
    if status != OK:
        L = lib()
        detail = L.swg_roi_last_error(plan).decode(errors="replace") if plan is not None or status != OK else ""
        raise SwgRoiError(status, f"{what}: {L.swg_roi_status_str(status).decode()} ({detail})")
