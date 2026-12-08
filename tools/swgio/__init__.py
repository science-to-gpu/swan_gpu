"""swgio -- readers for the artefacts of the SWAN_GPU oracle.

    from swgio import SwgspFile          # savepoint files written by the `inst` oracle (SWGSP v1)
    from swgio import read_hotfile       # SWAN unformatted hotfile (bit-preserving final state)
"""
from .swgsp import SwgspFile, Record, SwgspError, CLASS_NAMES
from .hotfile import read_hotfile
from .quirks import undefined_mask, quirk_mask, QUIRKS

__all__ = ["SwgspFile", "Record", "SwgspError", "CLASS_NAMES", "read_hotfile", "undefined_mask", "quirk_mask", "QUIRKS"]
