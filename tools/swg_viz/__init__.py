"""Generic SWAN 41.51 / SWAN_GPU to SWG-VIZ/1 3D visualization bridge.

Pure Python 3 standard-library package (zero third-party dependencies; runs from
the repository `tools/` directory using `tools/swgcmp/strictjson.py`).
Converts regular, axis-aligned Cartesian SWAN MATLAB Level-5 (.mat) block
outputs (LAYOUT 3), optional 2D spectral files (SPECOUT SPEC2D), optional
bathymetry grids, and optional INPUT metadata into strict finite SWG-VIZ/1 JSON
and optional north-up lossless 16-bit/8-bit PNG texture packs for Unreal Engine
5, Blender, Unity, Godot, and WebGPU.
"""

SCHEMA_VERSION = "SWG-VIZ/1"
TEXTURES_MANIFEST_SCHEMA = "SWG-VIZ-TEXTURES/1"
G_ACCEL = 9.80665
RHO_SWAN_DEFAULT = 1025.0
GRAV_SWAN_DEFAULT = 9.81
RHO_WATER = RHO_SWAN_DEFAULT

__all__ = [
    "SCHEMA_VERSION",
    "TEXTURES_MANIFEST_SCHEMA",
    "G_ACCEL",
    "RHO_SWAN_DEFAULT",
    "GRAV_SWAN_DEFAULT",
    "RHO_WATER",
]
