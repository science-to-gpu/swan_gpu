#!/usr/bin/env python3
"""V4-PROD step receipts (lane m1b-v4-prod r1; Sol r1 Class A #1).  CPU only, no GPU command.

  v4_receipt.py write  --work W --step S --commit C --mode M --twin T [--exe EXE] --rc RC
  v4_receipt.py verify --work W --step S --commit C --mode M --twin T [--exe EXE]
  v4_receipt.py host-mode                  (oracle fingerprint attestation; prints exact_elf_pin | cross_host_bitexact_hotfiles)
  v4_receipt.py cache-check --work W       (W/cache_check.json: bands identity + reference outputs under the host mode)

A step of scripts/gate_v4_prod.sh is complete only through its RECEIPT W/receipts/<step>.json, written atomically (temp +
rename) and only after the step exited 0 AND every required output exists (run directories: run.json with exit_code 0 and
norm_end true, no severe error).  The receipt binds the commit, mode, configuration (twin, candidate executable, manifest),
the code hash of the gate (tests/v4_prod, scripts/gate_v4_prod.sh, tools/swgcmp, tools/swgio, the PROPOSED tolerance tables),
the receipts of every earlier step (input chain) and the SHA-256 of every required output.  `verify` (resume and scorer)
re-hashes every output and re-checks every run.json; any difference -> the step is redone (shell) or FAILs (scorer).
Bare marker files (the r0 `done/` directory) are never trusted.
r2 (Sol r1 Pass-2 #1): the outputs of a run step are EVERY file of every run directory (console.log, PRINT, swg_final.hot,
every .mat/.spc/.tab/.vts output, run.json, nestbnd_*, the staged INPUT and bathymetry/wind inputs, .v4_deck_edit, ...),
not a required subset, and the scene step binds every file under W/scene/ (perturbation and cold runs).  A judge input
edited after the receipt (e.g. Haringvliet's console.log stop 18 -> 17) invalidates the receipt.  The shell's per-run
resume additionally requires the run's SEAL (`<rundir>.seal.json`, all-file SHA-256 map written right after a successful
run): a run whose files differ from its seal is rerun, never re-receipted as is.
r3 (Sol Pass-3 #1): the `oracles` receipt also binds the reference-build ATTESTATION read later by the cache builder and the
shell: oracle/build/{serial,ref64,fma}.fingerprint, their .build.log and cmake/oracle_pin.txt (all required, SHA-256 bound;
the pin and oracle/SHA256SUMS are also part of the code hash) and checks them on write AND verify (fingerprint exe_sha256 ==
the built swan.exe, serial == manifest pin == cmake/oracle_pin.txt with the pin's flags and tarball, ref64 flags == manifest
ref64_flags).  An edited fingerprint (e.g. ref64 flags -> -O2) invalidates the receipt in the scorer and on shell resume;
a semantically wrong one can never be (re)sealed.  The attestation is LIVE checkout state: scripts/gate_v4_prod.sh scores
before its hygiene removes oracle/build/<variant>/ (the fingerprints stay); a later rerun finds no swan.exe and rebuilds.
"""
import argparse
import copy
import glob
import hashlib
import json
import math
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v4lib as L  # noqa: E402

# lane m2-evlib-migrate (D-EVLIB-MIG): type-exact JSON equality and the run.json predicate come from the ONE shared
# standard-library validator tests/lib/swg_evidence.py (bound into code_sha(), so a receipt names the validator it used)
_CHECKOUT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _CHECKOUT not in sys.path:
    sys.path.insert(0, _CHECKOUT)
from tests.lib import swg_evidence as E  # noqa: E402

STEPS = ("oracles", "anchors", "cache", "layer2_runs", "layer1", "layer2", "rotation", "scene", "layer3", "mutants", "selftest")
VARIANTS_L1 = ("serial", "ref64")


ORACLE_VARIANTS = ("serial", "ref64", "fma")
# r3 (Sol Pass-3 #1): every attestation file read after the oracles step (build_ref64_cache.py ref64.fingerprint, the
# shell's serial.fingerprint pin check, the pin itself) is a required, hash-bound output of the oracles step
ATTEST_FILES = tuple(f"oracle/build/{v}.{x}" for v in ORACLE_VARIANTS for x in ("fingerprint", "build.log")) + ("cmake/oracle_pin.txt",)


def code_files():
    R = L.ROOT
    fs = [os.path.join(R, "scripts", "gate_v4_prod.sh"), os.path.join(R, "cmake", "oracle_pin.txt"), os.path.join(R, "oracle", "SHA256SUMS"),
          os.path.join(R, "tests", "lib", "__init__.py"), os.path.join(R, "tests", "lib", "swg_evidence.py")]   # shared validator
    for pat in ("tests/v4_prod/*.py", "tests/v4_prod/*.sh", "tests/v4_prod/*.json", "tools/swgcmp/*.py", "tools/swgio/*.py",
                "tests/tolerances/*.proposed.json", "tests/cases/*/case.json"):   # xhost: pinned reference outputs bound
        fs += glob.glob(os.path.join(R, pat))
    return sorted(set(fs))


def code_sha():
    h = hashlib.sha256()
    for f in code_files():
        h.update(os.path.relpath(f, L.ROOT).encode() + b"\0" + L.sha256(f).encode() + b"\n")
    return h.hexdigest()


def config(mode, twin, exe):
    return {"mode": mode, "twin": twin, "exe": exe or None, "exe_sha256": L.sha256(exe) if exe and os.path.isfile(exe) else None,
            "manifest_sha256": L.sha256(os.path.join(L.HERE, "v4_manifest.json"))}


def _sha_obj(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True, allow_nan=False).encode()).hexdigest()


def run_dirs(step, mode, twin, man):
    """Run directories a step must leave behind: (relative dir, required files)."""
    out = []
    if step == "anchors":
        for a in man["anchors"]:
            c = a["case"]
            out += [(f"runs/{c}-serial", ["run.json", "swg_final.hot", "PRINT"]), (f"runs/{c}-serialstrip", ["run.json", "swg_final.hot", "PRINT"]),
                    (f"runs/{c}-ref64", ["run.json", "swg_final.hot", "PRINT"])]
    elif step == "layer2_runs":
        cen = man["layer2"]["census"]
        vs = ["serial", "fma"] + (["gpu"] if mode == "gpu" else [])
        for c in man["layer2"]["decks"]:
            for v in vs:
                out.append((f"runs/{c}-{v}", ["run.json", "swg_final.hot", "PRINT"] + list(cen[c]["mat_outputs"])))
        for c in man["layer2"]["forced_iterations"]:
            for v in ("serial", "fma"):
                out.append((f"runs/{c}-{v}-forced", ["run.json", "swg_final.hot", "PRINT"] + list(man["layer2"]["census"][c]["mat_outputs"])))
    elif step == "rotation":                                            # lane m1b-f1-v4-ratify: rotation decks (v4_rot.py plan)
        rot = man["rotation"]
        for v in ("serial", twin):
            for fam, f in rot["families"].items():
                for deg, dk in f["decks"].items():
                    out.append((f"runs/rot-{fam}{deg}-{v}", ["run.json", "swg_final.hot", "PRINT", dk["mat"]]))
    return out


def tree_files(d):
    """Every regular file (symlinks followed for files) under directory d, relative to d, sorted."""
    out = []
    for r, ds, fs in os.walk(d):
        ds.sort()
        for f in fs:
            p = os.path.join(r, f)
            if os.path.isfile(p):
                out.append(os.path.relpath(p, d))
    return sorted(out)


def tree_sha(d):
    return {f: L.sha256(os.path.join(d, f)) for f in tree_files(d)}


def seal_path(d):
    return os.path.normpath(d) + ".seal.json"


def seal_run(d):
    """Seal a finished run directory (only after run.json records exit 0 + norm_end)."""
    ok, why = run_json_ok(os.path.join(d, "run.json"))
    if not ok:
        return False, why
    L.dump({"schema": "swg-v4-runseal-1", "files_sha256": tree_sha(d)}, seal_path(d))
    return True, None


def run_sealed_ok(d):
    """Shell resume predicate of one run: run.json exit 0 + norm_end, a non-empty hotfile and every file equal to its seal."""
    ok, why = run_json_ok(os.path.join(d, "run.json"))
    if not ok:
        return False, why
    h = os.path.join(d, "swg_final.hot")
    if not (os.path.isfile(h) and os.path.getsize(h) > 0):
        return False, "no hotfile"
    try:
        sd = L.load_strict(seal_path(d))
    except Exception as e:                                              # noqa: BLE001 - no / unreadable seal: rerun
        return False, f"seal: {e}"[:200]
    if sd.get("schema") != "swg-v4-runseal-1" or sd.get("files_sha256") != tree_sha(d):
        return False, "run files differ from the seal"
    return True, None


def required_outputs(step, mode, twin, man):
    """Required output files of a step (relative to W; '@root/' = relative to the checkout)."""
    an = [a["id"] for a in man["anchors"]]
    decks = man["layer2"]["decks"]
    if step == "oracles":
        return [f"@root/oracle/build/{v}/swan.exe" for v in ORACLE_VARIANTS] + [f"@root/{f}" for f in ATTEST_FILES]
    if step in ("anchors", "layer2_runs"):
        return [f"{d}/{f}" for d, fs in run_dirs(step, mode, twin, man) for f in fs]
    if step == "rotation":
        return [f"{d}/{f}" for d, fs in run_dirs(step, mode, twin, man) for f in fs] + ["rot/serial.json", f"rot/{twin}.json"]
    if step == "cache":
        return ["v4_bands.json", "cache_check.json", "cache/SHA256SUMS.json"] + [f"cache/{a}.npz" for a in an]
    if step == "layer1":
        return [f"l1/{a}.{v}.json" for a in an for v in VARIANTS_L1 + (twin,)]
    if step == "layer2":
        out = [f"l2/{c}.{v}.json" for c in decks for v in ("serial", twin)]
        for c in man["layer2"]["forced_iterations"]:
            out += [f"l2_forced_{c}.serial.json", f"l2_forced_{c}.{twin}.json"]
        return out
    if step == "scene":
        return ["scene.json"]                                           # + every file under W/scene/ (check_outputs)
    if step == "layer3":
        return ["l3/serial.json", f"l3/{twin}.json"]
    if step == "mutants":
        return ["mutants.json"]
    if step == "selftest":
        return ["judge_selftest.json"]
    raise KeyError(step)


def _path(W, rel):
    return os.path.join(L.ROOT, rel[6:]) if rel.startswith("@root/") else os.path.join(W, rel)


def run_json_ok(p):
    """(ok, why) of one run directory's run.json: a strict JSON object with exit_code exactly int 0, norm_end exactly true,
    status absent or "ok", severe absent or exactly int 0 (E.run_json_errors; r1 Neon minor #3: `false` is not 0)."""
    try:
        d = L.load_strict(p)
    except Exception as e:                                              # noqa: BLE001 - unreadable evidence fails closed
        return False, f"{p}: {e}"[:200]
    errs = E.run_json_errors(d)
    return not errs, None if not errs else f"{p}: {'; '.join(errs)}"[:300]


# ---- lane m2-cp2-v4-xhost: cross-host oracle attestation (FINDINGS E16, tests/perf/cp2_manifest.json host.serial_pin_note) ----
# The serial ELF hash depends on the toolchain prefix (sm120-host /opt/swan_gpu_env builds 013bcd2f... from the
# identical tarball, patches, flags and gcc 14.3.0-20).  Two host attestation modes, decided by the attested serial ELF alone:
#   exact_elf_pin                 serial ELF == manifest pin: rebuilt bands == committed bands in every key but manifest_sha256
#   cross_host_bitexact_hotfiles  serial ELF != pin: accepted ONLY when every source / patch / flags / compile-line / live-exe
#                                 fingerprint check passes, the rebuilt bands equal the committed bands bit for bit in every
#                                 key except manifest_sha256 and the per-anchor host ELF hashes attestation.{serial,ref64}_exe_
#                                 sha256 (which must be 64-hex AND equal the local fingerprints), and every serial anchor run
#                                 reproduces every pinned reference output of tests/cases/<case>/case.json byte for byte.
# The reference-output check is required in BOTH modes (stricter on dev-host, never looser).  Committed tests/v4_prod/v4_bands.json
# and reference.bands_content_sha256 are never touched; the mode is recorded in W/cache_check.json and W/gate.json only.
HOST_MODES = ("exact_elf_pin", "cross_host_bitexact_hotfiles")
HOST_ELF_KEYS = ("serial_exe_sha256", "ref64_exe_sha256")   # the only band keys that may differ across hosts
ORACLE_COMPILE_LINES = "72"                                 # gfortran -c lines of `make ser` (SWAN 41.51, every variant)
ORACLE_PATCHES_SHA256 = "79752f54273a8e8db6292762883a50d6c981ee12c7420e48c280d03761e038be"   # cat oracle/patches/*.patch
PRISTINE_PATCHES = "none (pristine source)"                 # oracle/tools/build_variant.sh fma (pristine source)
FMA_FLAGS = "-O2 -mfma -ffp-contract=fast"                  # oracle/tools/build_variant.sh fma
REQUIRED_REFERENCE_CASES = ("haringvliet01", "canairy_parent", "canairy_nest")
_HEX64 = re.compile(r"[0-9a-f]{64}")
# lane m2-cp2-sm120-fixes (FINDINGS E40c, L0275): on sm120-host (Ubuntu glibc) the 19/19 serial32 reference outputs and
# every serial32 anchor hotfile were bit-identical to dev-host (Fedora glibc), but ref64 (-fdefault-real-8) differed by ~1 FP64
# ULP (glibc libm), e.g. A1 all_energetic hs band 9.69652878102245e-07 vs 9.696528782132674e-07 (1.1e-16), so the ref64
# hotfile / parent NESTOUT hashes and some float band statistics are not bitwise portable across glibc versions.  ONLY under
# cross_host_bitexact_hotfiles: (1) the ref64 output hashes XHOST_REF64_HASHES may differ (both 64-hex), (2) every ref64-dependent float (XHOST_BAND_TOL_PATH)
# of the band document may differ by |a - b| <= max(XHOST_BAND_ABS_TOL, XHOST_BAND_REL_TOL * max(|a|, |b|))
# (math.isclose(rel_tol=1e-11, abs_tol=1e-12)); everything else -- structure, keys, counts, ints, bools, strings, None, masks,
# modes, iterations, serial / serialstrip hotfile hashes, the serial parent NESTOUT hash -- stays type-exact.  exact_elf_pin
# stays bit-exact everywhere.  The maxima are recorded in the attestation detail (max_band_abs_diff, max_band_rel_diff,
# max_band_tol_ratio <= 1, band_float_diffs).  The committed tests/v4_prod/v4_bands.json is never touched.
XHOST_BAND_REL_TOL = 1e-11
XHOST_BAND_ABS_TOL = 1e-12
XHOST_REF64_HASHES = (("hot_sha256", "ref64"), ("nest_chain", "ref64_parent_nestout_sha256"))


def _hex64(x):
    return isinstance(x, str) and _HEX64.fullmatch(x) is not None


# r1 (Neon Pass-1 A1): the ONE strict validator of a recorded host attestation document (host_attestation() below; W/
# cache_check.json, W/gate.json host_attestation_detail).  Used by v4_score.py (c1), v4_gpu.py (g1) and tests/perf/
# cp2_score.py (v4-prewarm-ok, v4-gate).  cp2_score.py is standard-library only: it loads exactly the names of
# HOST_DETAIL_SHARED from this file's source (ast) -- keep them free of v4lib / numpy and of any other module global.
HOST_DETAIL_KEYS = ("host_attestation", "mode_by_fingerprints", "pinned_serial_exe_sha256", "serial_exe_sha256", "ref64_exe_sha256",
                    "fma_exe_sha256", "fingerprints_ok", "bands_content_identical", "reference_outputs_ok",
                    "reference_outputs_checked", "reference_cases", "errors",
                    "band_float_diffs", "max_band_abs_diff", "max_band_rel_diff", "max_band_tol_ratio")
HOST_DETAIL_SHARED = ("_HEX64", "HOST_MODES", "REQUIRED_REFERENCE_CASES", "HOST_DETAIL_KEYS", "_hex64", "host_attestation_detail_ok",
                      "XHOST_BAND_REL_TOL", "XHOST_BAND_ABS_TOL", "_band_diff_stats_ok")


def _band_diff_stats_ok(mode, det):
    """E40c: the recorded band float-difference statistics of a host attestation detail -> (ok, reason).  Exact types (int /
    float, never bool), finite, >= 0; exact_elf_pin: no float differs (0 / 0.0 / 0.0 / 0.0); cross_host_bitexact_hotfiles:
    max_band_tol_ratio <= 1 (every differing float within max(abs_tol, rel_tol x magnitude)), no differing float <-> all maxima
    0.0, a differing float <-> all three maxima > 0, max_band_rel_diff <= 2 and > 1 only with max_band_abs_diff <=
    XHOST_BAND_ABS_TOL (a near-zero sign crossing).  The values themselves are re-derived by
    v4_score.py c1 (cache_check.json must equal the live re-derivation type-exactly): a forged maximum fails there."""
    n = det["band_float_diffs"]
    if type(n) is not int or n < 0:
        return False, f"band_float_diffs {n!r} (need an int >= 0)"
    vals = {}
    for k in ("max_band_abs_diff", "max_band_rel_diff", "max_band_tol_ratio"):
        v = det[k]
        if type(v) is not float or v != v or v in (float("inf"), float("-inf")) or v < 0.0:
            return False, f"{k} {v!r} (need a finite float >= 0)"
        vals[k] = v
    a, r, q = vals["max_band_abs_diff"], vals["max_band_rel_diff"], vals["max_band_tol_ratio"]
    if mode == "exact_elf_pin" and (n != 0 or a != 0.0 or r != 0.0 or q != 0.0):
        return False, f"exact_elf_pin with band float differences ({n}, abs {a!r}, rel {r!r}, ratio {q!r})"
    if q > 1.0:
        return False, f"max_band_tol_ratio {q!r} > 1 (a band float outside rel {XHOST_BAND_REL_TOL!r} / abs {XHOST_BAND_ABS_TOL!r})"
    if n == 0 and (a != 0.0 or r != 0.0 or q != 0.0):
        return False, f"band_float_diffs 0 with nonzero maxima (abs {a!r}, rel {r!r}, ratio {q!r})"
    if n > 0 and not (a > 0.0 and r > 0.0 and q > 0.0):
        return False, f"band_float_diffs {n} with a zero maximum (abs {a!r}, rel {r!r}, ratio {q!r})"
    # r1 (Neon Pass-1 A2): q <= 1 bounds |a - b| <= max(abs_tol, rel_tol x m), so |a - b| / m > 1 only for an opposite-sign pair
    # with |a| + |b| = |a - b| <= XHOST_BAND_ABS_TOL (e.g. +1e-19 vs -1e-19 -> 2.0); never above 2.
    if r > 2.0:
        return False, f"max_band_rel_diff {r!r} > 2"
    if r > 1.0 and a > XHOST_BAND_ABS_TOL:
        return False, f"max_band_rel_diff {r!r} > 1 with max_band_abs_diff {a!r} > {XHOST_BAND_ABS_TOL!r} (no sign-crossing pair)"
    return True, "ok"


def host_attestation_detail_ok(mode, det, pin):
    """-> (ok, reason).  ok only when det is exactly a passing host_attestation() document of mode for the manifest serial pin:
    the exact key set, both mode fields == mode, pinned_serial_exe_sha256 == pin (64-hex), 64-hex serial / ref64 / fma ELF
    hashes with serial == pin iff exact_elf_pin (!= pin iff cross_host_bitexact_hotfiles), fingerprints_ok /
    bands_content_identical / reference_outputs_ok exactly True (never 1), errors exactly [], reference_cases a list of unique
    non-empty strings containing every REQUIRED_REFERENCE_CASES case, reference_outputs_checked an int (never a bool) >= the
    number of reference cases."""
    if type(mode) is not str or mode not in HOST_MODES:
        return False, f"host_attestation {mode!r} not in {HOST_MODES!r}"
    if type(det) is not dict:
        return False, f"host_attestation_detail is a {type(det).__name__}, not an object"
    if sorted(det) != sorted(HOST_DETAIL_KEYS):
        return False, (f"host_attestation_detail keys: missing {sorted(set(HOST_DETAIL_KEYS) - set(det))} "
                       f"extra {sorted(set(det) - set(HOST_DETAIL_KEYS))}")
    if det["host_attestation"] != mode or det["mode_by_fingerprints"] != mode:
        return False, f"host_attestation_detail mode {det['host_attestation']!r} / {det['mode_by_fingerprints']!r} != {mode!r}"
    if not _hex64(pin) or det["pinned_serial_exe_sha256"] != pin:
        return False, f"pinned_serial_exe_sha256 {str(det['pinned_serial_exe_sha256'])[:20]!r} != the manifest pin"
    for k in ("serial_exe_sha256", "ref64_exe_sha256", "fma_exe_sha256"):
        if not _hex64(det[k]):
            return False, f"{k} {str(det[k])[:20]!r} is not a 64-hex ELF hash"
    if mode == "exact_elf_pin" and det["serial_exe_sha256"] != pin:
        return False, f"exact_elf_pin with a serial ELF {det['serial_exe_sha256'][:12]}.. that is not the pin"
    if mode == "cross_host_bitexact_hotfiles" and det["serial_exe_sha256"] == pin:
        return False, "cross_host_bitexact_hotfiles with the pinned serial ELF (must be exact_elf_pin)"
    for k in ("fingerprints_ok", "bands_content_identical", "reference_outputs_ok"):
        if det[k] is not True:
            return False, f"{k} {det[k]!r} is not exactly true"
    if type(det["errors"]) is not list or det["errors"] != []:
        return False, f"errors {str(det['errors'])[:120]!r} != []"
    rc = det["reference_cases"]
    if (type(rc) is not list or not rc or not all(type(c) is str and c.strip() == c and c for c in rc)
            or len(set(rc)) != len(rc)):
        return False, f"reference_cases {str(rc)[:120]} is not a list of unique non-empty strings"
    lack = [c for c in REQUIRED_REFERENCE_CASES if c not in rc]
    if lack:
        return False, f"reference_cases lack {lack}"
    n = det["reference_outputs_checked"]
    if type(n) is not int or n < len(rc):
        return False, f"reference_outputs_checked {n!r} (need an int >= {len(rc)})"
    sok, swhy = _band_diff_stats_ok(mode, det)
    if not sok:
        return False, swhy
    return True, f"ok ({mode})"


def _patches_sha(R):
    fs = sorted(glob.glob(os.path.join(R, "oracle", "patches", "*.patch")))
    h = hashlib.sha256()
    for f in fs:
        with open(f, "rb") as fh:
            h.update(fh.read())
    return h.hexdigest() if fs else None


def _sums_tarball(R):
    try:
        with open(os.path.join(R, "oracle", "SHA256SUMS")) as f:
            hits = [ln.split()[0] for ln in f if ln.split()[1:2] == ["swan4151.tar.gz"]]
    except OSError:
        return None
    return hits[0] if len(hits) == 1 else None


def oracle_attestation(man, root=None):
    """Live reference-build attestation -> (mode | None, errors, detail).  mode is decided ONLY when every fingerprint check
    passes: serial ELF == manifest pin -> exact_elf_pin, else cross_host_bitexact_hotfiles (which still needs bands_mismatch
    == [] and reference_outputs errors == [] to be accepted)."""
    R = root or L.ROOT
    ref = man["reference"]
    det = {"pinned_serial_exe_sha256": ref["serial_exe_sha256"]}
    miss = [f for f in ATTEST_FILES if not os.path.isfile(os.path.join(R, f))]
    if miss:
        return None, [f"attestation missing {miss}"], det
    try:                                                                # r4: ONE strict parser (v4lib.parse_kv_strict), duplicate key = fail
        kv = {f: L.parse_kv_strict(os.path.join(R, f)) for f in ATTEST_FILES if not f.endswith(".build.log")}
    except (OSError, ValueError) as e:
        return None, [f"attestation unparsable: {e}"[:300]], det
    errs = []
    pin = kv["cmake/oracle_pin.txt"]
    if pin.get("exe_sha256") != ref["serial_exe_sha256"]:
        errs.append("cmake/oracle_pin.txt exe_sha256 != manifest serial_exe_sha256")
    if not _hex64(pin.get("tarball_sha256")) or pin.get("tarball_sha256") != _sums_tarball(R):
        errs.append("cmake/oracle_pin.txt tarball_sha256 != oracle/SHA256SUMS swan4151.tar.gz")
    if pin.get("compile_lines", ORACLE_COMPILE_LINES) != ORACLE_COMPILE_LINES:
        errs.append(f"cmake/oracle_pin.txt compile_lines != {ORACLE_COMPILE_LINES}")
    if pin.get("patches_sha256", ORACLE_PATCHES_SHA256) != ORACLE_PATCHES_SHA256:
        errs.append("cmake/oracle_pin.txt patches_sha256 != the preregistered oracle/patches digest")
    if _patches_sha(R) != ORACLE_PATCHES_SHA256:
        errs.append("oracle/patches/*.patch content != the preregistered digest")
    want = {"serial": (pin.get("flags"), ORACLE_PATCHES_SHA256), "ref64": (ref["ref64_flags"], ORACLE_PATCHES_SHA256),
            "fma": (FMA_FLAGS, PRISTINE_PATCHES)}
    for v in ORACLE_VARIANTS:
        fp = kv[f"oracle/build/{v}.fingerprint"]
        exe = os.path.join(R, "oracle", "build", v, "swan.exe")
        if fp.get("variant") != v:
            errs.append(f"{v}.fingerprint variant {fp.get('variant')}")
        if not _hex64(fp.get("exe_sha256")) or not os.path.isfile(exe) or fp.get("exe_sha256") != L.sha256(exe):
            errs.append(f"{v}.fingerprint exe_sha256 is not the built {v}/swan.exe")
        if fp.get("tarball_sha256") != pin.get("tarball_sha256"):
            errs.append(f"{v}.fingerprint tarball_sha256 != cmake/oracle_pin.txt")
        if fp.get("compile_lines") != ORACLE_COMPILE_LINES:
            errs.append(f"{v}.fingerprint compile_lines {fp.get('compile_lines')} != {ORACLE_COMPILE_LINES}")
        if fp.get("flags") is None or fp.get("flags") != want[v][0]:
            errs.append(f"{v}.fingerprint flags {fp.get('flags')!r} != {want[v][0]!r}"
                        + (" (serial vs cmake/oracle_pin.txt)" if v == "serial" else " (ref64 vs manifest ref64_flags)" if v == "ref64" else ""))
        if fp.get("patches_sha256") != want[v][1]:
            errs.append(f"{v}.fingerprint patches_sha256 {str(fp.get('patches_sha256'))[:24]!r} != {want[v][1][:24]!r}")
        det[f"{v}_exe_sha256"] = fp.get("exe_sha256")
    if errs:
        return None, errs, det
    return ("exact_elf_pin" if det["serial_exe_sha256"] == ref["serial_exe_sha256"] else "cross_host_bitexact_hotfiles"), [], det


def attest_errors(man, root=None):
    """r3: the oracle attestation must be self-consistent and match the preregistration (checked on write AND verify).
    m2-cp2-v4-xhost: mode-agnostic here (a cross-host serial ELF is decided at the cache step, bands + reference outputs)."""
    _, errs, _ = oracle_attestation(man, root)
    return [e if e.startswith("attestation") else f"attestation: {e}" for e in errs]


def _diff_paths(a, b, lim=8):
    """Paths where the rebuilt (a) and committed (b) JSON values differ, type-exact (r1, Neon Pass-1 A2): E.diff_paths compares
    the type FIRST and never through == (True == 1, 1 == 1.0 in Python), always recurses, compares floats by repr (bit-exact
    round trip, -0.0 != 0.0) and refuses non-finite floats and non-JSON types."""
    return [x.replace(": only in first", ": only in rebuilt").replace(": only in second", ": only in committed")
            for x in E.diff_paths(a, b, limit=lim)]


exact_equal = E.exact_equal     # type-exact JSON equality (bool is not int, int is not float, lists element-wise)


# r1 (Neon Pass-1 A1): the ONLY band-document floats that depend on ref64 (glibc libm) and may take the XHOST_BAND_* allowance;
# every other float (precision/*, strata_rule/*, hs_vs_mat/*, worst/serial32, mask_branch hs_serial32) stays bit-exact.
XHOST_BAND_TOL_PATH = re.compile(
    r"/anchors/[^/]+/(?:bands/[^/]+/[^/]+/(?:band|rms|signed_bias_mean|ref64_abs_max|worst/ref64)"
    r"|transect_bins/[^/]+/[^/]+/(?:band|ref64_peak)|mask_branch/points/[0-9]+/hs_ref64)")


def new_band_stats():
    return {"band_float_diffs": 0, "max_band_abs_diff": 0.0, "max_band_rel_diff": 0.0, "max_band_tol_ratio": 0.0}


def _tol_diff(a, b, path, out, st, lim=8):
    """E40c cross-host band comparison: type-exact everywhere (bool is not int, int is not float), dict keys and list lengths
    equal, non-floats via E.diff_paths; two finite floats at a ref64-dependent path (XHOST_BAND_TOL_PATH) that differ (by repr: -0.0 != 0.0) are accepted only within
    |a - b| <= max(XHOST_BAND_ABS_TOL, XHOST_BAND_REL_TOL * max(|a|, |b|)) and counted in st (max abs / rel / tol ratio)."""
    if type(a) is not type(b):
        out.append(f"{path or '/'}: type {type(a).__name__} != {type(b).__name__}")
    elif type(a) is dict:
        ka, kb = set(a), set(b)
        for k in sorted(ka ^ kb, key=str):
            out.append(f"{path}/{k}: only in {'rebuilt' if k in ka else 'committed'}")
        for k in sorted(ka & kb, key=str):
            _tol_diff(a[k], b[k], f"{path}/{k}", out, st, lim)
    elif type(a) is list:
        if len(a) != len(b):
            out.append(f"{path}: list length {len(a)} != {len(b)}")
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                _tol_diff(x, y, f"{path}/{i}", out, st, lim)
    elif type(a) is float:
        if not (math.isfinite(a) and math.isfinite(b)):
            out.append(f"{path}: non-finite float {a!r} / {b!r}")
        elif repr(a) != repr(b) and a == b:                             # -0.0 vs 0.0: a sign, never a libm ULP
            out.append(f"{path}: signed zero {a!r} != {b!r}")
        elif repr(a) != repr(b) and XHOST_BAND_TOL_PATH.fullmatch(path) is None:
            out.append(f"{path}: {a!r} != {b!r} (not a ref64-dependent band float: bit-exact cross-host)")
        elif repr(a) != repr(b):
            d = abs(a - b)
            m = max(abs(a), abs(b))
            allow = max(XHOST_BAND_ABS_TOL, XHOST_BAND_REL_TOL * m)
            st["band_float_diffs"] += 1
            st["max_band_abs_diff"] = max(st["max_band_abs_diff"], d)
            st["max_band_rel_diff"] = max(st["max_band_rel_diff"], d / m if m > 0.0 else 0.0)
            st["max_band_tol_ratio"] = max(st["max_band_tol_ratio"], d / allow)
            if not d <= allow:
                out.append(f"{path}: {a!r} != {b!r} (|diff| {d:.3e} > cross-host allowance {allow:.3e}: rel {XHOST_BAND_REL_TOL!r}"
                           f" / abs {XHOST_BAND_ABS_TOL!r})")
    else:
        out += [f"{path}{x if x.startswith('/') or not x else ' ' + x}" for x in E.diff_paths(a, b, limit=lim)]


def bands_mismatch(rebuilt, committed, mode, det, stats=None):
    """Differences of the rebuilt band document from the committed one under a host attestation mode ([] = accepted).
    exact_elf_pin: every key but manifest_sha256 equal.  cross_host_bitexact_hotfiles: additionally only the per-anchor host
    ELF hashes attestation.{serial,ref64}_exe_sha256 may differ; the rebuilt ones must be 64-hex and equal the local
    fingerprints, the committed ones 64-hex with the committed serial ELF == the manifest pin.  E40c (lane
    m2-cp2-sm120-fixes): under cross_host_bitexact_hotfiles also the ref64 output hashes XHOST_REF64_HASHES (both sides
    64-hex) and the band floats within the XHOST_BAND_* allowance (_tol_diff); `stats` (a dict, new_band_stats()) receives
    the float-difference maxima."""
    st = new_band_stats() if stats is None else stats
    if mode not in HOST_MODES:
        return [f"host attestation mode {mode!r}"]
    if not (isinstance(rebuilt, dict) and isinstance(committed, dict)):
        return ["band documents are not JSON objects"]
    a = {k: copy.deepcopy(v) for k, v in rebuilt.items() if k != "manifest_sha256"}
    b = {k: copy.deepcopy(v) for k, v in committed.items() if k != "manifest_sha256"}
    bad = []
    for k_, e in (a.get("anchors") or {}).items() if isinstance(a.get("anchors"), dict) else ():
        at = e.get("attestation") if isinstance(e, dict) else None
        for key in HOST_ELF_KEYS:                                       # both modes: rebuilt host ELFs == the local fingerprints
            if isinstance(at, dict) and det.get(key) is not None and at.get(key) != det[key]:
                bad.append(f"rebuilt {k_}: attestation.{key} != local oracle/build fingerprint")
    if mode == "cross_host_bitexact_hotfiles":
        for side, d in (("rebuilt", a), ("committed", b)):
            an = d.get("anchors")
            if not isinstance(an, dict) or not an:
                bad.append(f"{side} bands without anchors")
                continue
            for k_, e in an.items():
                at = e.get("attestation") if isinstance(e, dict) else None
                if not isinstance(at, dict):
                    bad.append(f"{side} {k_}: no attestation")
                    continue
                for key in HOST_ELF_KEYS:
                    v = at.pop(key, None)
                    if not _hex64(v):
                        bad.append(f"{side} {k_}: attestation.{key} {str(v)[:20]!r} is not a 64-hex ELF hash")
                    elif side == "rebuilt" and det.get(key) is None:
                        bad.append(f"rebuilt {k_}: no local {key} fingerprint to bind attestation.{key}")
                    elif side == "committed" and key == "serial_exe_sha256" and v != det.get("pinned_serial_exe_sha256"):
                        bad.append(f"committed {k_}: attestation.serial_exe_sha256 != manifest pin")
                for grp, key in XHOST_REF64_HASHES:                     # E40c: ref64 outputs are glibc-libm dependent
                    g = at.get(grp)
                    if grp == "nest_chain" and g is None:
                        continue                                        # anchors without a nest chain (exact None compare below)
                    if not isinstance(g, dict) or not _hex64(g.pop(key, None)):
                        bad.append(f"{side} {k_}: attestation.{grp}.{key} missing or not a 64-hex hash")
        tol = []
        _tol_diff(a, b, "", tol, st)
        bad += [f"bands differ: {x}" for x in tol[:8]]
        return bad
    bad += [f"bands differ: {x}" for x in _diff_paths(a, b)]          # r1 A2: never gated on a != b (True == 1 == 1.0)
    return bad


def reference_outputs(runs, man, root=None):
    """Every serial anchor run (runs/<case>-serial) vs the pinned reference outputs of tests/cases/<case>/case.json, byte for
    byte (FINDINGS E16).  The cases of REQUIRED_REFERENCE_CASES must carry outputs.  -> (errors, {case/file: sha256})."""
    R = root or L.ROOT
    errs, checked = [], {}
    for c in sorted({a["case"] for a in man["anchors"]}):
        try:
            cj = L.load_strict(os.path.join(R, "tests", "cases", c, "case.json"))
        except Exception as e:                                          # noqa: BLE001 - unreadable reference fails closed
            errs.append(f"{c}: case.json unreadable {e}"[:200])
            continue
        rf = cj.get("reference") if isinstance(cj, dict) else None
        outs = rf.get("outputs") if isinstance(rf, dict) else None
        if not isinstance(outs, dict) or not outs:
            if c in REQUIRED_REFERENCE_CASES:
                errs.append(f"{c}: case.json has no reference.outputs")
            continue
        if rf.get("exe_sha256") != man["reference"]["serial_exe_sha256"]:
            errs.append(f"{c}: case.json reference.exe_sha256 is not the manifest serial pin")
        for f, want in sorted(outs.items()):
            if not _hex64(want) or not isinstance(f, str) or os.path.basename(f) != f or f in ("", ".", ".."):
                errs.append(f"{c}: malformed reference output {str(f)[:40]!r}")
                continue
            q = os.path.join(runs, f"{c}-serial", f)
            got = L.sha256(q) if os.path.isfile(q) else None
            checked[f"{c}/{f}"] = got
            if got != want:
                errs.append(f"{c}/{f}: serial output {str(got)[:12]} != case.json reference {want[:12]}")
    missing = [c for c in REQUIRED_REFERENCE_CASES if not any(k.startswith(c + "/") for k in checked)]
    if missing:
        errs.append(f"required reference cases not checked {missing}")
    return errs, checked


def host_attestation(W, man, root=None, rebuilt=None, committed=None):
    """The complete host attestation of a gate work dir (cache step, scorer): oracle fingerprints, band identity under the
    mode, pinned reference outputs of the serial anchor runs.  host_attestation is the mode only when ALL hold, else None."""
    R = root or L.ROOT
    mode, ferr, det = oracle_attestation(man, R)
    try:
        rb = rebuilt if rebuilt is not None else L.load_strict(os.path.join(W, "v4_bands.json"))
        cb = committed if committed is not None else L.load_strict(os.path.join(R, "tests", "v4_prod", "v4_bands.json"))
        st = new_band_stats()
        berr = bands_mismatch(rb, cb, mode, det, st) if mode else ["no host attestation mode (fingerprint checks failed)"]
    except Exception as e:                                              # noqa: BLE001 - unreadable bands fail closed
        berr = [f"bands unreadable {e}"[:200]]
    if berr:                                                            # statistics only of an accepted comparison
        st = new_band_stats()
    rerr, checked = reference_outputs(os.path.join(W, "runs"), man, R)
    ok = mode in HOST_MODES and not ferr and not berr and not rerr
    doc = {"host_attestation": mode if ok else None, "mode_by_fingerprints": mode,
           "pinned_serial_exe_sha256": det.get("pinned_serial_exe_sha256"),
           **{f"{v}_exe_sha256": det.get(f"{v}_exe_sha256") for v in ORACLE_VARIANTS},
           "fingerprints_ok": not ferr, "bands_content_identical": not berr, "reference_outputs_ok": not rerr,
           "reference_outputs_checked": len(checked), "reference_cases": sorted({k.split("/")[0] for k in checked}),
           "errors": (ferr + berr + rerr)[:24], **st}
    return doc


def check_outputs(W, step, mode, twin, man):
    errs, shas = [], {}
    if step == "oracles":
        errs += attest_errors(man)
    for rel in required_outputs(step, mode, twin, man):
        p = _path(W, rel)
        if not os.path.isfile(p):
            errs.append(f"missing {rel}")
            continue
        shas[rel] = L.sha256(p)
        if rel.endswith("/run.json"):
            ok, why = run_json_ok(p)
            if not ok:
                errs.append(why)
    # r2: every file of every run directory (and of W/scene) is an output of its step -- any judge input is bound
    trees = [d for d, _ in run_dirs(step, mode, twin, man)] + (["scene"] if step == "scene" else [])
    for d in trees:
        if not os.path.isdir(os.path.join(W, d)):
            if step == "scene":
                errs.append(f"missing {d}/")
            continue
        for f in tree_files(os.path.join(W, d)):
            rel = f"{d}/{f}"
            if rel not in shas:
                shas[rel] = L.sha256(os.path.join(W, rel))
    return errs, shas


def receipt_path(W, step):
    return os.path.join(W, "receipts", step + ".json")


def prior_chain(W, step):
    out = {}
    for s in STEPS[:STEPS.index(step)]:
        p = receipt_path(W, s)
        out[s] = L.sha256(p) if os.path.exists(p) else None
    return out


def write(W, step, commit, mode, twin, exe, rc, man=None):
    man = man or L.load_strict(os.path.join(L.HERE, "v4_manifest.json"))
    p = receipt_path(W, step)
    if os.path.exists(p):
        os.remove(p)
    if rc != 0:
        return 1, [f"step rc {rc}"]
    errs, shas = check_outputs(W, step, mode, twin, man)
    chain = prior_chain(W, step)
    if any(v is None for v in chain.values()):
        errs.append(f"earlier step without receipt: {[k for k, v in chain.items() if v is None]}")
    if errs:
        return 1, errs
    os.makedirs(os.path.dirname(p), exist_ok=True)
    cfg = config(mode, twin, exe)
    L.dump({"schema": "swg-v4-receipt-1", "step": step, "commit": commit, "mode": mode, "config": cfg, "config_sha256": _sha_obj(cfg),
            "code_sha256": code_sha(), "rc": 0, "inputs": {"prior_receipts_sha256": chain}, "outputs_sha256": shas}, p)
    return 0, []


def verify(W, step, commit, mode, twin, exe, man=None):
    man = man or L.load_strict(os.path.join(L.HERE, "v4_manifest.json"))
    p = receipt_path(W, step)
    if not os.path.exists(p):
        return False, ["no receipt"]
    try:
        r = L.load_strict(p)
    except Exception as e:                                              # noqa: BLE001
        return False, [f"unreadable receipt: {e}"[:200]]
    errs = []
    cfg = config(mode, twin, exe)
    for k, want in (("schema", "swg-v4-receipt-1"), ("step", step), ("commit", commit), ("mode", mode), ("rc", 0),
                    ("config_sha256", _sha_obj(cfg)), ("code_sha256", code_sha())):
        if r.get(k) != want:
            errs.append(f"{k}: receipt {str(r.get(k))[:40]} != {str(want)[:40]}")
    if r.get("inputs", {}).get("prior_receipts_sha256") != prior_chain(W, step):
        errs.append("input chain (earlier receipts) changed")
    oerr, shas = check_outputs(W, step, mode, twin, man)
    errs += oerr
    if r.get("outputs_sha256") != shas:
        diff = sorted(k for k in set(shas) | set(r.get("outputs_sha256") or {}) if shas.get(k) != (r.get("outputs_sha256") or {}).get(k))
        errs.append(f"output hashes differ: {diff[:5]}")
    return not errs, errs


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["host-mode"]:                                       # gate oracles step: fingerprint attestation + mode
        man = L.load_strict(os.path.join(L.HERE, "v4_manifest.json"))
        mode, errs, det = oracle_attestation(man)
        print(f"[v4-receipt] host-mode {mode} serial_exe {str(det.get('serial_exe_sha256'))[:16]} pin "
              f"{str(det.get('pinned_serial_exe_sha256'))[:16]} errors {errs[:5]}")
        return 0 if mode in HOST_MODES and not errs else 1
    if argv[:1] == ["cache-check"]:                                     # gate cache step: W/cache_check.json (host attestation)
        sp = argparse.ArgumentParser()
        sp.add_argument("cmd")
        sp.add_argument("--work", required=True)
        b = sp.parse_args(argv)
        man = L.load_strict(os.path.join(L.HERE, "v4_manifest.json"))
        ha = host_attestation(b.work, man)
        cb = os.path.join(L.HERE, "v4_bands.json")
        L.dump({"identical": ha["bands_content_identical"], "committed_sha256": L.sha256(cb),
                "rebuilt_sha256": L.sha256(os.path.join(b.work, "v4_bands.json")) if os.path.isfile(os.path.join(b.work, "v4_bands.json")) else None,
                "host_attestation": ha["host_attestation"], "host_attestation_detail": ha}, os.path.join(b.work, "cache_check.json"))
        print(f"[v4-receipt] cache-check host_attestation={ha['host_attestation']} bands_identical={ha['bands_content_identical']} "
              f"reference_outputs={ha['reference_outputs_checked']} ok={ha['reference_outputs_ok']} errors={ha['errors'][:5]}")
        return 0 if ha["host_attestation"] in HOST_MODES else 1
    if argv[:1] in (["seal"], ["runok"]):                              # per-run seal (scripts/gate_v4_prod.sh runq)
        sp = argparse.ArgumentParser()
        sp.add_argument("cmd")
        sp.add_argument("--run", required=True)
        b = sp.parse_args(argv)
        ok, why = seal_run(b.run) if b.cmd == "seal" else run_sealed_ok(b.run)
        if not ok:
            print(f"[v4-receipt] {b.cmd} {b.run}: {why}", file=sys.stderr)
        return 0 if ok else 1
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("write", "verify"))
    ap.add_argument("--work", required=True)
    ap.add_argument("--step", required=True, choices=STEPS)
    ap.add_argument("--commit", required=True)
    ap.add_argument("--mode", required=True)
    ap.add_argument("--twin", required=True)
    ap.add_argument("--exe", default="")
    ap.add_argument("--rc", type=int, default=0)
    a = ap.parse_args(argv)
    if a.cmd == "write":
        rc, errs = write(a.work, a.step, a.commit, a.mode, a.twin, a.exe, a.rc)
        print(f"[v4-receipt] {a.step}: {'written' if rc == 0 else 'NOT written'} {errs[:5]}")
        return rc
    ok, errs = verify(a.work, a.step, a.commit, a.mode, a.twin, a.exe)
    print(f"[v4-receipt] {a.step}: {'valid' if ok else 'INVALID'} {errs[:5]}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
