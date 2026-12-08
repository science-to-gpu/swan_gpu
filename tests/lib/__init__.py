"""Shared, standard-library-only evidence helpers of SWAN_GPU gates and scorers (lane m2-evidence-lib, Fable Review #3 §4).

`tests.lib.swg_evidence` is the one strict JSON / KV loader, type-exact predicate, census, receipt and tool-output parser
module; `tests.lib.tamper_corpus` holds every historical Class-A scorer trap as a replayable tamper vector.  Nothing in
this package imports numpy or any third-party module: it works under `python3 -I`.
"""
