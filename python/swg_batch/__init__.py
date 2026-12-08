"""swg_batch -- Python front end of the SWAN_GPU batch / inverse pipeline (ADR-0005).  Pure ctypes + numpy.

  RoiPlan            swanout1-exact ROI observables from resident AC2 / COMPDA (cpu or cuda backend)
  DeviceArray        device memory without torch/cupy (swg_roi_dev_*), DLPack producer
  Stream             non-blocking CUDA stream without torch/cupy (swg_roi_dev_stream_*)
  from_dlpack        zero-copy consumer of any DLPack producer (numpy, torch, cupy, jax, swg_batch)
  tiler              VRAM auto-tiling pinned to the Tenerife profiles
  guards             inverse-config admission, convergence receipt, nest-boundary and PBOT/cf guards
  BatchEngine        persistent inverse-batch engine (libswg_batch.so): groups, update_bathymetry, warm starts, zero-copy ROI
"""
from ._capi import CANONICAL9, QTY, SwgRoiError, lib  # noqa: F401
from .dlpack import Buffer, from_dlpack  # noqa: F401
from .roi import (OVEXCV, DeviceArray, RoiPlan, Stream, default_params, frinth_from_frintf, have_cuda,  # noqa: F401
                  native_live, values_with_nan)
from . import guards, tiler  # noqa: F401
from .engine import BatchEngine  # noqa: F401

__all__ = ["RoiPlan", "DeviceArray", "Stream", "Buffer", "from_dlpack", "tiler", "guards", "SwgRoiError", "QTY", "CANONICAL9",
           "OVEXCV", "have_cuda", "default_params", "frinth_from_frintf", "values_with_nan", "lib", "BatchEngine"]
