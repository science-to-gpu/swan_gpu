#!/usr/bin/env python3
"""matrix_census.py - machine-checked SWAN 41.51 feature-matrix census (lane m5-matrix-census).

    python3 -I -B tools/matrix_census.py --root . [--write | --check | --print]

Scans the pristine SWAN 41.51 sources (external/swan4151/swan4151/*.ftn, *.ftn90) for every literal value that a
numerical option switch of the REGISTRY below is assigned (setter) or compared against (branch test), records the exact
`file:line` of each occurrence, cross-references features.yaml (rows + status) and src/abi/gate.cpp (kRows mirror and the
row ids evaluate_gate emits), and classifies every (option, value) into exactly one of

    host-io          handled by SWAN's own Fortran front end before/after the solve (no device kernel work)
    gpu-validated    features.yaml row status (strict profile, validated_scope)
    gpu-implemented  features.yaml row status
    release-1-gap    needed for the Local Functional Release (structured grids + canAIry_waves consumer needs)
    release-2-full   needed only for the Full Release (everything else SWAN 41.51 can reach)

--write   writes docs/FULL_RELEASE_MATRIX.json (deterministic, sorted, strict JSON)
--check   fail-closed verification (exit 0 only if all hold):
            * every cited file:line exists in external/swan4151 and its code text still matches the option token and
              value (re-derived, not trusted from the JSON)
            * every discovered (option, value) is classified exactly once; no policy entry is stale; no anchor is missing
            * every features.yaml row maps to a discovered SWAN value; gate.cpp kRows == features.yaml rows
            * the committed JSON equals the freshly generated census byte for byte
--print   writes the census JSON to stdout (no file written)

Standard library only (python3 -I -B); strict JSON via tests/lib/swg_evidence.py.  No build, no GPU, no network.
Release-1 / Release-2 split = Fable Review #3 question (4) "structured grids plus what canAIry_waves needs; the rest is
Release 2" - pending the owner's word; the policy is one table (POLICY) so a manager decision is a one-line change.
"""
import argparse
import hashlib
import os
import re
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
from tests.lib import swg_evidence as ev  # noqa: E402

SCHEMA = "swg.full_release_matrix/1"
SWAN_DIR = "external/swan4151/swan4151"
JSON_OUT = "docs/FULL_RELEASE_MATRIX.json"
MD_OUT = "docs/FULL_RELEASE_MATRIX.md"
CLASSES = ("host-io", "gpu-validated", "gpu-implemented", "release-1-gap", "release-2-full")
YAML_STATUS = {"gpu-validated", "gpu-implemented", "host-io", "cpu-only"}


class CensusError(ev.EvidenceError):
    """The census cannot be produced or does not verify (fail closed)."""


# ------------------------------------------------------------------------------------------------ option registry
# row: the features.yaml / gate.cpp id; var: SWAN 41.51 variable (swmod1.ftn SWCOMM*); kind int | logical (values "0"/"1",
# the gate.cpp num() convention) | presence (count option: "0" / ">0"); aliases: variables whose literal values reach
# `var` through a copy (`IWIND = LWINDM`, `PROPSC = PROPSN`), cited as "alias"; fmt: how features.yaml writes the value.

REGISTRY = [
    # ---- grid / geometry
    {"row": "grid.type", "var": "OPTG", "group": "grid", "kind": "int",
     "fmt": {"1": "regular", "3": "curvilinear", "5": "unstructured"}},
    {"row": "grid.oned", "var": "ONED", "group": "grid", "kind": "logical"},
    {"row": "grid.repeating_x", "var": "KREPTX", "group": "grid", "kind": "int"},
    {"row": "grid.spherical", "var": "KSPHER", "group": "grid", "kind": "int"},
    {"row": "mode.nstatc", "var": "NSTATC", "group": "mode", "kind": "int"},
    {"row": "init.icond", "var": "ICOND", "group": "mode", "kind": "int"},
    {"row": "depth.dyndep", "var": "DYNDEP", "group": "mode", "kind": "logical"},
    # ---- propagation
    {"row": "propagation.scheme", "var": "PROPSC", "group": "propagation", "kind": "int",
     "aliases": ["PROPSN", "PROPSS"], "fmt": "PROPSC={}"},
    {"row": "propagation.irefr", "var": "IREFR", "group": "propagation", "kind": "int"},
    {"row": "propagation.itfre", "var": "ITFRE", "group": "propagation", "kind": "int"},
    {"row": "diffraction.idiffr", "var": "IDIFFR", "group": "propagation", "kind": "int"},
    {"row": "current.icur", "var": "ICUR", "group": "propagation", "kind": "int"},
    {"row": "obstacles.numobs", "var": "NUMOBS", "group": "propagation", "kind": "presence"},
    # ---- sources
    {"row": "generation.igen", "var": "IGEN", "group": "sources", "kind": "int"},
    {"row": "wind.iwind", "var": "IWIND", "group": "sources", "kind": "int", "aliases": ["LWINDM"]},
    {"row": "wind.idrag", "var": "IDRAG", "group": "sources", "kind": "int"},
    {"row": "whitecapping.iwcap", "var": "IWCAP", "group": "sources", "kind": "int"},
    {"row": "quadruplets.iquad", "var": "IQUAD", "group": "sources", "kind": "int"},
    {"row": "triads.itriad", "var": "ITRIAD", "group": "sources", "kind": "int"},
    {"row": "triads.ibiph", "var": "IBIPH", "group": "sources", "kind": "int"},
    {"row": "breaking.isurf", "var": "ISURF", "group": "sources", "kind": "int"},
    {"row": "breaking.ifrsrf", "var": "IFRSRF", "group": "sources", "kind": "int"},
    {"row": "breaking.idisrf", "var": "IDISRF", "group": "sources", "kind": "int"},
    {"row": "friction.ibot", "var": "IBOT", "group": "sources", "kind": "int"},
    {"row": "friction.varfr", "var": "VARFR", "group": "sources", "kind": "logical"},
    {"row": "vegetation.iveg", "var": "IVEG", "group": "sources", "kind": "int"},
    {"row": "turbulence.iturbv", "var": "ITURBV", "group": "sources", "kind": "int"},
    {"row": "mud.imud", "var": "IMUD", "group": "sources", "kind": "int"},
    {"row": "ice.iice", "var": "IICE", "group": "sources", "kind": "int"},
    {"row": "bragg.ibrag", "var": "IBRAG", "group": "sources", "kind": "int"},
    {"row": "qcm.iqcm", "var": "IQCM", "group": "sources", "kind": "int"},
    {"row": "sources.offsrc", "var": "OFFSRC", "group": "sources", "kind": "logical"},
    {"row": "limiter.brescl", "var": "BRESCL", "group": "sources", "kind": "logical"},
    # ---- coupled solvers / host conventions
    {"row": "setup.lsetup", "var": "LSETUP", "group": "coupled", "kind": "int"},
    {"row": "surfbeat.lsrfb", "var": "LSRFB", "group": "coupled", "kind": "logical"},
    {"row": "convention.bnaut", "var": "BNAUT", "group": "host", "kind": "logical"},
]


# ------------------------------------------------------------------------------------------------ Fortran scanning
_STR = re.compile(r"'[^']*'|\"[^\"]*\"")
_CMP_OPS = r"(?:\.EQ\.|==|\.NE\.|/=)"
_INT = r"([+-]?\d+)(?![\d.EeDd_])"


def code_of(line, path):
    """The executable code text of one source line ('' for a comment / blank / preprocessor line): string literals are
    blanked, trailing `!` comments dropped, upper-cased.  Fixed form (.ftn): 'C', 'c', '*' or '!' in column 1 is a
    comment (SWAN's switch prefixes such as '!PUN' / '!MPI' are inactive in the serial reference build)."""
    if not line.strip():
        return ""
    if path.endswith(".ftn") and line[0] in "Cc*!":
        return ""
    s = line.lstrip()
    if s.startswith("!") or s.startswith("#"):
        return ""
    s = _STR.sub("''", line)
    if "!" in s:
        s = s[:s.index("!")]
    return s.rstrip().upper()


def _tok(var):
    return r"(?<![\w%])" + re.escape(var) + r"(?!\w)"


def patterns(opt, var):
    """(setter regex, test regex list) producing the literal value in group 1 (int) or a fixed value (logical)."""
    t = _tok(var)
    if opt["kind"] == "int":
        return [("set", re.compile(t + r"\s*=(?!=)\s*" + _INT), None)], [
            ("test", re.compile(t + r"\s*" + _CMP_OPS + r"\s*" + _INT), None),
            ("test", re.compile(r"(?<![\w.])" + r"([+-]?\d+)\s*" + _CMP_OPS + r"\s*" + t), None)]
    if opt["kind"] == "logical":
        return [("set", re.compile(t + r"\s*=(?!=)\s*\.TRUE\."), "1"),
                ("set", re.compile(t + r"\s*=(?!=)\s*\.FALSE\."), "0")], [
            ("test", re.compile(r"\.NOT\.\s*" + t), "0"),
            ("test", re.compile(r"(?<!\.NOT\.)(?<!\.NOT\. )(?:\(|\.AND\.|\.OR\.)\s*" + t + r"\s*(?:\)|\.AND\.|\.OR\.)"), "1"),
            ("test", re.compile(t + r"\s*(?:\.EQV\.|\.NEQV\.)"), None)]
    if opt["kind"] == "presence":
        return [("set", re.compile(t + r"\s*=(?!=)\s*0(?![\d.])"), "0")], [
            ("test", re.compile(t + r"\s*(?:\.GT\.|>)\s*0(?![\d.])"), ">0"),
            ("test", re.compile(t + r"\s*(?:\.EQ\.|==)\s*0(?![\d.])"), "0"),
            ("test", re.compile(t + r"\s*(?:\.NE\.|/=)\s*0(?![\d.])"), ">0")]
    raise CensusError("unknown option kind " + repr(opt["kind"]))


def swan_files(root):
    d = os.path.join(root, SWAN_DIR)
    if not os.path.isdir(d):
        raise CensusError("missing SWAN 41.51 source directory " + SWAN_DIR)
    out = sorted(f for f in os.listdir(d) if f.endswith(".ftn") or f.endswith(".ftn90"))
    if not out:
        raise CensusError("no *.ftn / *.ftn90 files in " + SWAN_DIR)
    return out


def read_lines(root, fname):
    with open(os.path.join(root, SWAN_DIR, fname), "rb") as f:
        raw = f.read()
    return raw.decode("latin-1").split("\n"), hashlib.sha256(raw).hexdigest()


def scan(root):
    """{row: {value: {"set": [cites], "test": [cites], "alias": [cites]}}} and the per-file sha256 manifest."""
    files = swan_files(root)
    found = {o["row"]: {} for o in REGISTRY}
    manifest = {}
    compiled = []
    for o in REGISTRY:
        for var in [o["var"]] + o.get("aliases", []):
            sets, tests = patterns(o, var)
            role_alias = var != o["var"]
            compiled.append((o, var, role_alias, sets + tests))
    for fname in files:
        lines, digest = read_lines(root, fname)
        manifest[fname] = digest
        for i, line in enumerate(lines, 1):
            code = code_of(line, fname)
            if not code:
                continue
            for o, var, is_alias, pats in compiled:
                if var not in code:
                    continue
                for role, rx, fixed in pats:
                    for m in rx.finditer(code):
                        val = fixed if fixed is not None else (m.group(1) if m.groups() else None)
                        if val is None:
                            val = "*"
                        if o["kind"] == "int":
                            val = str(int(val))
                        if o["kind"] == "presence" and val not in ("0", ">0"):
                            continue
                        key = "alias" if is_alias and role == "set" else role
                        cites = found[o["row"]].setdefault(val, {"set": [], "test": [], "alias": []})[key]
                        c = f"{fname}:{i}"
                        if c not in cites:
                            cites.append(c)
    return found, manifest


# ------------------------------------------------------------------------------------------------ classification policy
# (class, sprint, note) per discovered value of every option that features.yaml does not list.  Basis of a
# `gpu-validated` class outside features.yaml (machine-checked, see BASIS_CHECKS):
#   gate-off        src/abi/gate.cpp emits the option's row only when it is non-zero (`if (I("VAR", 0) != 0) row(...)`), so
#                   every admitted solve has it off; the value is the "off" value 0
#   slice           the option token appears in a slice admission predicate (src/point/{tcase,coastal_case,m1pos_case}.cpp)
#                   that gates the value (combination coverage is the predicate's, not a features.yaml row: debt D-M5-ROWS)
#   implied         the value only re-sets switches whose features.yaml rows are all gpu-validated (listed in IMPLIED)
R1, R2, HIO, VAL = "release-1-gap", "release-2-full", "host-io", "gpu-validated"
VAL_BASES = ("features.yaml", "gate-off", "slice", "implied")
SPRINTS = {
    "SP-A": "m3-varcf-b2 (in critic -> MERGE #39): Collins / Madsen friction + VARFR spatial cf",
    "SP-B": "m3-nstat-fullphys: NSTATC=1 full physics, S&L, time-varying depth, frequency shift",
    "SP-C": "m3-ext-phys-pack: GEN1/GEN2, GEN3 Komen/Janssen, extra breaking/quad/triad models",
    "SP-D": "m4-curv-currents: curvilinear grid + ambient currents",
    "SP-E": "m4-unstruct: unstructured mesh (OPTG=5) executor",
    "SP-F": "m5-src-ext: ST6, XNL exact quadruplets, drag / breaking / triad / friction variants",
    "SP-G": "m5-dissip-pack: vegetation, mud, sea ice, turbulence, Bragg, QC scattering",
    "SP-H": "m5-geo-coupled: set-up, surf beat, diffraction, obstacles, repeating x, 1-D mode",
}
POLICY = {
    "grid.type": {"3": (R2, "SP-D", "curvilinear grid"), "5": (R2, "SP-E", "unstructured mesh")},
    "grid.oned": {"1": (R2, "SP-H", "1-D mode")},
    "grid.repeating_x": {"1": (R2, "SP-H", "repeating (circular) x direction")},
    "mode.nstatc": {"-1": (HIO, "-", "unset sentinel before the COMPUTE command; resolved by the front end")},
    "init.icond": {**{v: (HIO, "-", "initial spectrum built / hotfile read by the Fortran front end before the solve")
                      for v in ("0", "1", "2", "3")},
                   "4": (R1, "SP-B", "HOTSTART: swancom1.ftn:1453,3460 disable PRECOR + SPREDT inside the solver; "
                                     "hosted stationary solves refuse it (src/point/tcase.cpp:425), only the "
                                     "FullPhysEngine inverse warm-start implements it")},
    "depth.dyndep": {"0": (VAL, "slice", "depth constant in time (tcase.cpp)"),
                     "1": (R1, "SP-B", "time-dependent depth / water level")},
    "propagation.scheme": {"3": (R1, "SP-B", "S&L third-order scheme (nonstationary default)")},
    "propagation.irefr": {"0": (R2, "SP-H", "refraction off (OFF REF): refused by every GPU slice, "
                                            "src/point/tcase.cpp:434 requires IREFR = 1"),
                          "1": (VAL, "slice", "refraction on")},
    "propagation.itfre": {"0": (R2, "SP-H", "no frequency shift (OFF FSH): refused by every GPU slice, "
                                            "src/point/tcase.cpp:434 requires ITFRE = 1"),
                          "1": (R1, "SP-B", "SWAN default; admitted as a no-op under DYNDEP=0, ICUR=0; active "
                                            "frequency shift (DYNDEP / currents) pending SP-B / SP-D")},
    "diffraction.idiffr": {"0": (VAL, "gate-off", "no diffraction"), "1": (R2, "SP-H", "phase-decoupled diffraction")},
    "current.icur": {"0": (VAL, "gate-off", "no currents"), "1": (R2, "SP-D", "ambient currents")},
    "obstacles.numobs": {"0": (VAL, "gate-off", "no obstacles"), ">0": (R2, "SP-H", "obstacles / transmission")},
    "generation.igen": {"1": (R2, "SP-C", "GEN1"), "2": (R2, "SP-C", "GEN2"),
                        "3": (VAL, "slice", "GEN3 (m1pos_case.cpp)"), "4": (R2, "SP-G", "GEN4 (QC scattering)")},
    "wind.iwind": {"1": (R2, "SP-C", "GEN1 wind"), "2": (R2, "SP-C", "GEN2 wind"),
                   "3": (R2, "SP-C", "GEN3 Komen (Snyder)"), "4": (R2, "SP-C", "GEN3 Janssen"),
                   "8": (R2, "SP-F", "ST6 wind input")},
    "wind.idrag": {"1": (VAL, "slice", "Wu drag (m1pos_case.cpp IDRAG=1)"),
                   **{v: (R2, "SP-F", "alternative drag formulation") for v in ("2", "3", "4", "5", "6")}},
    "whitecapping.iwcap": {"1": (R2, "SP-C", "Komen"), "2": (R2, "SP-C", "Janssen"),
                           "3": (R2, "SP-F", "Longuet-Higgins"), "4": (R2, "SP-F", "Battjes-Janssen WCAP"),
                           "5": (R2, "SP-F", "Komen + Battjes-Janssen"), "8": (R2, "SP-F", "ST6 whitecapping")},
    "quadruplets.iquad": {"1": (R2, "SP-C", "DIA semi-implicit"), "3": (R2, "SP-C", "DIA fully explicit"),
                          **{v: (R2, "SP-F", "multi-DIA / XNL exact quadruplets") for v in ("4", "8", "51", "52", "53")}},
    "triads.itriad": {"2": (R2, "SP-C", "SPB triads"), "3": (R2, "SP-F", "FTIM triads"),
                      "11": (R2, "SP-F", "LTA variant (group velocity)")},
    "triads.ibiph": {"1": (VAL, "slice", "Eldeberky biphase (m1pos_case.cpp)"),
                     **{v: (R2, "SP-F", "alternative biphase") for v in ("0", "2", "3")}},
    "breaking.isurf": {"2": (R2, "SP-C", "Thornton-Guza"), "3": (R2, "SP-C", "Battjes-Janssen variable gamma"),
                       **{v: (R2, "SP-F", "alternative breaking model") for v in ("4", "6", "7")}},
    "breaking.ifrsrf": {"0": (VAL, "slice", "frequency-independent breaking"), "1": (R2, "SP-F", "frequency-dependent")},
    "breaking.idisrf": {"0": (VAL, "slice", "isotropic breaking"), "1": (R2, "SP-F", "directional breaking")},
    "friction.ibot": {"2": (R1, "SP-A", "Collins"), "3": (R1, "SP-A", "Madsen"),
                      "4": (R2, "SP-F", "JONSWAP variable (depth-dependent cf)"), "5": (R2, "SP-F", "ripples (41.51)")},
    "friction.varfr": {"0": (VAL, "slice", "uniform friction coefficient"),
                       "1": (R1, "SP-A", "spatially variable friction (ADR-0005 ABI (f))")},
    "vegetation.iveg": {"0": (VAL, "gate-off", "off"), "1": (R2, "SP-G", "vegetation"), "2": (R2, "SP-G", "vegetation v2")},
    "turbulence.iturbv": {"0": (VAL, "gate-off", "off"), "1": (R2, "SP-G", "turbulent viscosity")},
    "mud.imud": {"0": (VAL, "gate-off", "off"), "1": (R2, "SP-G", "fluid mud")},
    "ice.iice": {"0": (VAL, "gate-off", "off"), **{v: (R2, "SP-G", "sea ice model") for v in ("1", "2", "3", "4", "5", "6")}},
    "bragg.ibrag": {"0": (VAL, "gate-off", "off"),
                    **{v: (R2, "SP-G", "Bragg scattering (IBRAG=4 empty arm, round1_astra)") for v in ("1", "2", "3", "4")}},
    "qcm.iqcm": {"0": (VAL, "gate-off", "off"), "1": (R2, "SP-G", "QC scattering"), "2": (R2, "SP-G", "QC scattering v2")},
    "sources.offsrc": {"0": (VAL, "implied", "sources per their own rows"),
                       "1": (VAL, "implied", "OFF SOURCES zeroes every source switch (swanpre1.ftn OFF handler)")},
    "limiter.brescl": {"1": (VAL, "slice", "rescale on (tcase.cpp)"), "0": (R2, "SP-F", "OFF RESCALE")},
    "setup.lsetup": {"0": (VAL, "gate-off", "off"), "1": (R2, "SP-H", "wave-induced set-up"),
                     "2": (R2, "SP-H", "set-up with nest boundary")},
    "surfbeat.lsrfb": {"0": (VAL, "gate-off", "off"), "1": (R2, "SP-H", "surf beat")},
    "convention.bnaut": {"0": (HIO, "-", "Cartesian direction convention (front-end conversion)"),
                         "1": (HIO, "-", "nautical convention (front-end conversion; exported for nest boundaries)")},
}
IMPLIED = {"sources.offsrc": ["wind.iwind=0", "whitecapping.iwcap=0", "quadruplets.iquad=0", "breaking.isurf=0",
                              "triads.itriad=0", "friction.ibot=0"]}
PREDICATE_FILES = ["src/point/tcase.cpp", "src/point/coastal_case.cpp", "src/point/m1pos_case.cpp"]

SPRINT_PLAN = {  # file-disjoint ownership + estimates for the §3 blueprint ([I] = estimate)
    "SP-A": {"owns": "src/phys/sbot.h (IBOT 2/3 arms), friction table upload in src/abi", "model": "Neon critic -> merge",
             "deps": "-", "regs": "0 growth [M] (da77197)", "fixtures": "m3_varfr_*, m3_ibot2, m3_ibot3 (lane)"},
    "SP-B": {"owns": "src/phys/transport_sl.h (new), src/phys/transport_fshift.h (new), src/point/m1pos_case.cpp NSTATC arm",
             "model": "gemini-4-neon high", "deps": "SP-A merged (shared m1pos_case.cpp)",
             "regs": "S&L stencil +2 AC1 planes, <= 96 regs target [I]",
             "fixtures": "nonstationary Haringvliet S&L, tide DYNDEP deck, Canairy nonstationary parent"},
    "SP-C": {"owns": "src/phys/swind_gen12.h, src/phys/swind_komen.h, src/phys/swcap_kj.h, src/phys/ssurf_ext.h, "
                     "src/phys/snl_dia_ext.h, src/phys/triad_spb.h (all new)",
             "model": "gemini-4-neon high", "deps": "after SP-B (m1pos_case.cpp admission edits serialised)",
             "regs": "per-term template arms, no growth of default kernel [I]",
             "fixtures": "one deck per (option, value) + GEN1/GEN2 decks with branch witness"},
    "SP-D": {"owns": "src/phys/curvilinear.h, src/phys/currents.h (m4-curv-currents-prep), src/sched curvilinear levels",
             "model": "claude-opus-5-5 high", "deps": "m4-curv-currents-prep fixtures",
             "regs": "+4 regs for current velocities in propagation [I]", "fixtures": "6 prep fixtures (lane m4-curv-currents-prep)"},
    "SP-E": {"owns": "src/unstruct/** (new executor), ADR-0007", "model": "claude-opus-5-5 high (months-scale [I])",
             "deps": "m4-unstruct-dag DAG + 3 fixtures", "regs": "new executor", "fixtures": "3 OPTG=5 fixtures (lane m4-unstruct-dag)"},
    "SP-F": {"owns": "src/phys/st6.h, src/phys/xnl.h, src/phys/drag_ext.h, src/phys/ssurf_ext2.h, src/phys/triad_ext.h, "
                     "src/phys/sbot_ext.h (all new)", "model": "gemini-4-neon high (XNL) + claude-opus-5-5 high",
             "deps": "SP-C (shares admission switch layout)", "regs": "XNL needs a separate kernel (large tables) [I]",
             "fixtures": "one deck per value, XNL vs WRT reference arm"},
    "SP-G": {"owns": "src/phys/veg.h, src/phys/mud.h, src/phys/ice.h, src/phys/turb.h, src/phys/bragg.h, src/phys/qcm/** (new)",
             "model": "claude-opus-5-5 high", "deps": "-", "regs": "separate source arms, gated off by default [I]",
             "fixtures": "one deck per value; QCM needs FFT work arrays (DOUBLE, FINDINGS S4)"},
    "SP-H": {"owns": "src/phys/setup.h, src/phys/diffr.h, src/phys/obstacle.h, src/sched (repeating x / 1-D), src/phys/surfbeat.h (new)",
             "model": "claude-opus-5-5 high", "deps": "set-up needs its own elliptic solver (new kernel)",
             "regs": "diffraction +1 coefficient plane [I]", "fixtures": "obstacle transmission deck, set-up deck, 1-D deck"},
}


# ------------------------------------------------------------------------------------------------ repo cross-reference
_YAML_ROW = re.compile(r"^  - \{id: ([a-z0-9_.]+), value: (\"[^\"]*\"|[^,]+), status: ([a-z-]+), slice: ([a-z0-9-]+), "
                       r"tests: \[([A-Z0-9, ]*)\]\}\s*$")


def yaml_rows(root):
    """features.yaml `rows:` (one flow mapping per line, the check_features.py format) -> [(id, value, status, slice)]."""
    path = os.path.join(root, "features.yaml")
    with open(path, encoding="utf-8") as f:
        lines = f.read().split("\n")
    out, inside = [], False
    for n, ln in enumerate(lines, 1):
        if re.match(r"^rows:\s*$", ln):
            if inside or out:
                raise CensusError("features.yaml: `rows:` declared twice")
            inside = True
            continue
        if inside:
            if re.match(r"^\S", ln):
                inside = False
                continue
            if not ln.strip() or ln.strip().startswith("#"):
                continue
            m = _YAML_ROW.match(ln)
            if not m:
                raise CensusError(f"features.yaml:{n}: unparsed row line")
            val = m.group(2).strip().strip('"')
            if m.group(3) not in YAML_STATUS:
                raise CensusError(f"features.yaml:{n}: unknown status {m.group(3)!r}")
            out.append((m.group(1), val, m.group(3), m.group(4)))
    if not out:
        raise CensusError("features.yaml: no rows")
    keys = [(r[0], r[1]) for r in out]
    if len(set(keys)) != len(keys):
        raise CensusError("features.yaml: duplicate (id, value) row")
    return out


_GATE_ROW = re.compile(r'^\s*\{"([a-z0-9_.]+)", "([^"]*)", FeatureStatus::(\w+)\},\s*$')
_GATE_STATUS = {"HostIo": "host-io", "CpuOnly": "cpu-only", "GpuImplemented": "gpu-implemented", "GpuValidated": "gpu-validated"}


def gate_info(root):
    """src/abi/gate.cpp -> (kRows [(id, value, status)], ids emitted by evaluate_gate, ids emitted only when non-zero)."""
    with open(os.path.join(root, "src/abi/gate.cpp"), encoding="utf-8") as f:
        src = f.read()
    if src.count("const StatusRow kRows[] = {") != 1:
        raise CensusError("gate.cpp: kRows[] must be declared exactly once")
    body = src[src.index("const StatusRow kRows[] = {"):]
    body = body[len("const StatusRow kRows[] = {"):body.index("\n};")]
    rows = []
    for ln in body.split("\n"):
        if not ln.strip() or ln.strip().startswith("//"):
            continue
        m = _GATE_ROW.match(ln)
        if not m or m.group(3) not in _GATE_STATUS:
            raise CensusError("gate.cpp: unparsed kRows line " + ln.strip()[:80])
        rows.append((m.group(1), m.group(2), _GATE_STATUS[m.group(3)]))
    emitted = sorted(set(re.findall(r'\brow\("([a-z0-9_.]+)"', src)))
    # `if (I("VAR", 0) != 0) row("id", num(I("VAR", 0)));` (int / logical) or, for a count switch of kind "presence",
    # `if (I("VAR", 0) != 0) row("id", ">0");` (lane stage2-s2-session-glue: obstacles.numobs carries its presence value)
    off_rx = (r'if \(I\("(\w+)", 0\) != 0\) row\("([a-z0-9_.]+)", num\(I\("\1", 0\)\)\);',
              r'if \(I\("(\w+)", 0\) != 0\) row\("([a-z0-9_.]+)", ">0"\);')
    presence = {o["row"] for o in REGISTRY if o["kind"] == "presence"}
    off_vars = {}
    for k, rx in enumerate(off_rx):
        for m in re.finditer(rx, src):
            if k == 1 and m.group(2) not in presence:
                raise CensusError(f"gate.cpp: row {m.group(2)!r} emits \">0\" but is not a presence option")
            off_vars[m.group(2)] = m.group(1)
    off_only = sorted(off_vars)
    return rows, emitted, off_only, off_vars


def predicate_tokens(root):
    out = {}
    for p in PREDICATE_FILES:
        with open(os.path.join(root, p), encoding="utf-8") as f:
            out[p] = f.read()
    return out


def routine_index(lines, fname):
    """[(start_line, name)] of SUBROUTINE / FUNCTION headers (code lines only), in file order."""
    rx = re.compile(r"^\s*(?:(?:RECURSIVE|PURE|ELEMENTAL|INTEGER|REAL|LOGICAL|DOUBLE PRECISION)\s+)*"
                    r"(?:SUBROUTINE|FUNCTION)\s+(\w+)")
    out = []
    for i, ln in enumerate(lines, 1):
        c = code_of(ln, fname)
        if c and not c.lstrip().startswith("END"):
            m = rx.match(c)
            if m:
                out.append((i, m.group(1)))
    return out


def routine_of(index, line):
    name, start = "(file scope)", 0
    for s, n in index:
        if s > line:
            break
        name, start = n, s
    return name, start


# ------------------------------------------------------------------------------------------------ census
def row_value(opt, v):
    fmt = opt.get("fmt")
    if type(fmt) is dict:
        return fmt.get(v, f"{opt['var']}={v}")
    if type(fmt) is str:
        return fmt.format(v)
    return v


def build(root):
    found, manifest = scan(root)
    yrows = yaml_rows(root)
    grows, emitted, off_only, off_vars = gate_info(root)
    preds = predicate_tokens(root)
    errors = []
    if sorted((r[0], r[1], r[2]) for r in yrows) != sorted(grows):
        errors.append("gate.cpp kRows != features.yaml rows (id, value, status)")
    ystat = {(r[0], r[1]): r for r in yrows}
    reg_ids = {o["row"] for o in REGISTRY}
    for gid in emitted:
        if gid not in reg_ids:
            errors.append(f"gate.cpp emits row {gid!r} that the census registry does not know")
    files_lines, rindex = {}, {}
    for fname in manifest:
        lines, _ = read_lines(root, fname)
        files_lines[fname] = lines
        rindex[fname] = routine_index(lines, fname)

    options, used_yaml, used_policy = [], set(), set()
    for o in REGISTRY:
        vals = found[o["row"]]
        if not vals:
            errors.append(f"{o['row']}: no SWAN 41.51 occurrence of {o['var']} found (missing provenance)")
        pol = POLICY.get(o["row"], {})
        for pv in pol:
            if pv not in vals:
                errors.append(f"{o['row']}={pv}: policy entry without SWAN 41.51 provenance (stale)")
        vout = []
        for v in sorted(vals, key=lambda s: (len(s), s)):
            c = vals[v]
            rv = row_value(o, v)
            rec = {"value": v, "row_value": rv, "set": c["set"], "test": c["test"], "alias": c["alias"]}
            routines = set()
            for cite in c["test"] + c["set"]:
                fn, ln = cite.rsplit(":", 1)
                routines.add(f"{fn}:{routine_of(rindex[fn], int(ln))[0]}")
            rec["routines"] = sorted(routines)
            yk = (o["row"], rv)
            if yk in ystat:
                used_yaml.add(yk)
                st = ystat[yk][2]
                if st == "cpu-only":
                    st = None
                else:
                    rec.update({"class": st, "basis": "features.yaml", "sprint": "-", "slice": ystat[yk][3],
                                "note": "features.yaml row"})
            else:
                st = None
            if st is None:
                if v not in pol:
                    errors.append(f"{o['row']}={v}: unclassified SWAN 41.51 value ({', '.join((c['set'] + c['test'])[:2])})")
                    continue
                used_policy.add((o["row"], v))
                cls, tag, note = pol[v]
                if cls not in CLASSES:
                    errors.append(f"{o['row']}={v}: unknown class {cls!r}")
                    continue
                rec.update({"class": cls, "note": note, "slice": "-"})
                if cls == VAL:
                    rec["sprint"] = "-"
                    rec["basis"] = tag
                    errors.extend(_basis_errors(o, v, tag, off_vars, preds, ystat))
                else:
                    rec["basis"] = "policy"
                    rec["sprint"] = tag
                    if cls == HIO and tag != "-":
                        errors.append(f"{o['row']}={v}: host-io value carries a sprint")
                    if cls in (R1, R2) and tag not in SPRINTS:
                        errors.append(f"{o['row']}={v}: unknown sprint {tag!r}")
            vout.append(rec)
        gate_kind = "row" if o["row"] in emitted else "none"
        if o["row"] in off_only:
            gate_kind = "row-if-nonzero"
        pf = sorted(p for p, s in preds.items() if re.search(r"(?<!\w)" + re.escape(o["var"]) + r"(?!\w)", s, re.I))
        options.append({"row": o["row"], "var": o["var"], "group": o["group"], "kind": o["kind"],
                        "aliases": o.get("aliases", []), "gate": gate_kind, "predicates": pf, "values": vout})
    for yk in ystat:
        if yk not in used_yaml:
            errors.append(f"features.yaml row {yk[0]}={yk[1]} has no SWAN 41.51 provenance in the census")
    errors.extend(verify_cites(options, files_lines))
    counts = {c: 0 for c in CLASSES}
    for o in options:
        for v in o["values"]:
            counts[v["class"]] += 1
    by_basis = {b: 0 for b in VAL_BASES}
    for o in options:
        for v in o["values"]:
            if v["class"] == VAL:
                by_basis[v["basis"]] = by_basis.get(v["basis"], 0) + 1
    sprint_rows = {}
    for o in options:
        for v in o["values"]:
            if v["class"] in (R1, R2):
                sprint_rows.setdefault(v["sprint"], []).append(f"{o['row']}={v['value']}")
    census = {
        "schema": SCHEMA,
        "source": {"dir": SWAN_DIR, "files": len(manifest), "sha256": manifest},
        "features_yaml_rows": len(yrows),
        "classes": list(CLASSES),
        "counts": counts,
        "gpu_validated_by_basis": by_basis,
        "total_values": sum(counts.values()),
        "options": options,
        "sprints": {k: {"title": SPRINTS[k], "rows": sorted(sprint_rows.get(k, [])), **SPRINT_PLAN[k],
                        "swan_routines": _sprint_routines(options, k), "swan_loc_touched": 0}
                    for k in sorted(SPRINTS)},
        "gate_audit": {"emitted_rows": emitted, "row_if_nonzero": off_only,
                       "unguarded": sorted(o["row"] for o in options
                                           if o["gate"] == "none" and not o["predicates"]
                                           and any(v["class"] not in (HIO,) for v in o["values"]))},
    }
    for k, s in census["sprints"].items():
        s["swan_loc_touched"] = _routine_loc(s["swan_routines"], rindex, files_lines)
    return census, errors


def _basis_errors(o, v, tag, off_vars, preds, ystat):
    if tag == "gate-off":
        if off_vars.get(o["row"]) != o["var"] or v not in ("0",):
            return [f"{o['row']}={v}: basis gate-off not proven by gate.cpp (needs `if (I(\"{o['var']}\", 0) != 0) row(...)`)"]
        return []
    if tag == "slice":
        if not any(re.search(r"(?<!\w)" + re.escape(o["var"]) + r"(?!\w)", s, re.I) for s in preds.values()):
            return [f"{o['row']}={v}: basis slice but {o['var']} appears in no slice predicate file"]
        return []
    if tag == "implied":
        bad = []
        for r in IMPLIED.get(o["row"], []):
            rid, rv = r.split("=", 1)
            if ystat.get((rid, rv), (0, 0, ""))[2] != "gpu-validated":
                bad.append(f"{o['row']}={v}: implied row {r} is not gpu-validated in features.yaml")
        if not IMPLIED.get(o["row"]):
            bad.append(f"{o['row']}={v}: basis implied without IMPLIED rows")
        return bad
    return [f"{o['row']}={v}: unknown gpu-validated basis {tag!r}"]


def _sprint_routines(options, k):
    out = set()
    for o in options:
        for v in o["values"]:
            if v.get("sprint") == k:
                out.update(r for r in v["routines"] if not r.endswith(":(file scope)"))
    return sorted(out)


HOST_FILES = ("swanpre1.ftn", "swanpre2.ftn", "swanout1.ftn", "swanout2.ftn", "swanser.ftn", "swanparll.ftn",
              "swanmain.ftn", "swn_outnc.ftn90")
DRIVERS = ("SWCOMP", "SWOMPU", "SWPRSET", "SWANCOMPUNSTRUC", "SOURCE", "ACTION")


def _routine_loc(routines, rindex, files_lines):
    """Lines of SWAN compute source spanned by the named routines (header to next header), excluding the front-end files
    (HOST_FILES, host-io by construction) and the sweep / source drivers (DRIVERS: dispatch only) [I: port-size bound]."""
    total = 0
    for r in routines:
        fn, name = r.split(":", 1)
        if fn in HOST_FILES or name in DRIVERS:
            continue
        idx = rindex[fn]
        for j, (s, n) in enumerate(idx):
            if n == name:
                e = idx[j + 1][0] if j + 1 < len(idx) else len(files_lines[fn]) + 1
                total += e - s
                break
    return total


def verify_cites(options, files_lines):
    """Re-derive every cited file:line: the line must exist and its code text must still carry the option token and value."""
    errs = []
    reg = {o["row"]: o for o in REGISTRY}
    for o in options:
        ro = reg[o["row"]]
        for v in o["values"]:
            for role in ("set", "test", "alias"):
                for cite in v[role]:
                    fn, _, ln = cite.rpartition(":")
                    lines = files_lines.get(fn)
                    if lines is None or not ln.isdigit() or not 1 <= int(ln) <= len(lines):
                        errs.append(f"{o['row']}={v['value']}: cited {cite} does not exist")
                        continue
                    code = code_of(lines[int(ln) - 1], fn)
                    hit = False
                    for var in [ro["var"]] + ro.get("aliases", []):
                        s, t = patterns(ro, var)
                        for _r, rx, fixed in (s if role in ("set", "alias") else t):
                            for m in rx.finditer(code):
                                got = fixed if fixed is not None else (m.group(1) if m.groups() else "*")
                                if ro["kind"] == "int" and got != "*":
                                    got = str(int(got))
                                if got == v["value"]:
                                    hit = True
                    if not hit:
                        errs.append(f"{o['row']}={v['value']}: cited {cite} does not carry {ro['var']} {role} {v['value']}")
    return errs


# ------------------------------------------------------------------------------------------------ outputs / CLI
def _all_lines(root):
    return {f: read_lines(root, f)[0] for f in swan_files(root)}

APPENDIX_B = """## Appendix B — read-only audit (lane contract item 2; grep-level [S], 2026-12-08, base `ea32181`)

- `tests/v4_prod/v4lib.py`: imports `load_strict` / `loads_strict` from `tools/swgcmp/strictjson.py` (line 31), not
  `tests/lib/swg_evidence.py`. Migration to `swg_evidence`: **open** (optional, D-EVLIB).
- `tools/swgcmp/strictjson.py`: own strict loader (`parse_float`, `parse_constant`, `object_pairs_hook`); it is on the
  `swg_evidence` lint exemption list (`_JSON_EXEMPT`). NUL-byte / lone-surrogate refusal of `swg_evidence.loads_strict`
  not present (grep) [S]. Migration: **open** (optional).
- `tests/batch/gate_m2.py`: private `loads_strict` (lines 66-67, raw `json.loads` with the three hooks). Migration to
  `swg_evidence`: **open** (optional).
- `D-P0-6-E2E` (STATE, #33): full GPU end-to-end runs still owed for `scripts/gate_m1b_windcap.sh`
  (`tests/m1b_windcap/gate_windcap.py`), `scripts/gate_m1b_coastal.sh` (`tests/m1b_coastal/gate_m1b_coastal.py`) and
  `scripts/gate_m1a_exec.sh` (`tests/exec/gate_m1a_exec.py`) — GPU jobs, not runnable in this lane (0-GPU contract).
- `m0-roof` / `m0-floor` (STATE `D-P2/P3/P4/ROOF`): roofline `L` for full physics unscored while `m0-roof` is parked;
  `m0-floor` merged (`905fdf6`), its quiet-host gate still awaits an idle dev-host. No item closable without GPU/quiet host.
"""


def _cite1(v):
    for role in ("set", "alias", "test"):
        if v[role]:
            return v[role][0]
    return "-"


def render_md(c):
    L = []
    a = L.append
    n = c["counts"]
    a("# FULL_RELEASE_MATRIX — SWAN 41.51 feature-matrix census (generated)")
    a("")
    a("Generated by `python3 -I -B tools/matrix_census.py --root . --write` from `" + SWAN_DIR + "` (" +
      str(c["source"]["files"]) + " files, sha256 per file in `" + JSON_OUT + "`), `features.yaml` (" +
      str(c["features_yaml_rows"]) + " rows) and `src/abi/gate.cpp`. Do not edit by hand: `--check` regenerates and "
      "compares this file and the JSON byte for byte and re-verifies every cited `file:line`.")
    a("")
    a("## 1. Summary")
    a("")
    a("Census unit = one discrete value of one SWAN 41.51 numerical option switch that the source assigns (literal setter or "
      "aliased copy) or tests (`.EQ.` / `==` / `.NE.` / logical test). Values only read from user input (`ININTG`) and "
      "never tested in a branch select no code path and are not counted. Combinations are NOT rows here: they stay "
      "the slice predicates' job (design §5).")
    a("")
    a("| class | values |")
    a("|---|---|")
    for k in CLASSES:
        a(f"| `{k}` | {n[k]} |")
    a(f"| **total** | **{c['total_values']}** |")
    a("")
    a("`gpu-validated` by basis (only `features.yaml` rows are manager-promoted; the others are implicit):")
    a("")
    a("| basis | values |")
    a("|---|---|")
    for k, cnt in c["gpu_validated_by_basis"].items():
        a(f"| `{k}` | {cnt} |")
    a(f"| **gpu-validated** | **{n['gpu-validated']}** |")
    a("")
    a("Basis of `gpu-validated`: `features.yaml` (" + str(c["gpu_validated_by_basis"].get("features.yaml", 0)) +
      " promoted rows) or, for values without an explicit row, a "
      "machine-checked basis: `gate-off` (gate.cpp emits the row only when non-zero, so admitted solves have it off), "
      "`slice` (option token present in a slice admission predicate — combination coverage belongs to that predicate; "
      "debt **D-M5-ROWS**: give these options explicit features.yaml/gate.cpp rows), `implied` (value only re-sets "
      "switches whose rows are all gpu-validated). Release split (pending owner, Fable Review #3 Q4): `release-1-gap` = "
      "structured grids + `canAIry_waves` consumer needs (nonstationary full physics, variable friction); every other "
      "branch is `release-2-full`.")
    a("")
    a("## 2. Matrix")
    a("")
    a("| option (var) | value | class | basis / sprint | gate | first provenance | #set | #test | note |")
    a("|---|---|---|---|---|---|---|---|---|")
    for o in c["options"]:
        for v in o["values"]:
            bs = v["basis"] if v["class"] in ("gpu-validated", "gpu-implemented") else v["sprint"]
            a(f"| `{o['row']}` ({o['var']}) | `{v['value']}` | `{v['class']}` | {bs} | {o['gate']} | `{_cite1(v)}` | "
              f"{len(v['set']) + len(v['alias'])} | {len(v['test'])} | {v['note']} |")
    a("")
    a("## 3. Parallel sprint blueprint (file-disjoint, 100 % Full Release)")
    a("")
    a("SWAN routines are derived from the cited branch lines (enclosing SUBROUTINE/FUNCTION). `SWAN compute LOC` = lines "
      "of those routines outside the front-end files and sweep/source drivers [I: upper bound of the port, not an "
      "estimate of new C++]. Owned files, model, registers and fixtures are the census' proposal [I] for the manager.")
    a("")
    for k, s in c["sprints"].items():
        a(f"### {k} — {s['title']}")
        a("")
        a(f"- rows ({len(s['rows'])}): " + (", ".join(f"`{r}`" for r in s["rows"]) or "-"))
        a(f"- owns: {s['owns']}")
        a(f"- model: {s['model']} · deps: {s['deps']}")
        a(f"- registers / SMEM: {s['regs']}")
        a(f"- oracle fixtures: {s['fixtures']}")
        a(f"- SWAN 41.51 routines ({len(s['swan_routines'])}): " + (", ".join(f"`{r}`" for r in s["swan_routines"]) or "-"))
        a(f"- SWAN compute LOC touched [I]: {s['swan_loc_touched']}")
        a("")
    a("Launch order [I]: SP-A (merge #39) ‖ SP-D prep ‖ SP-E prep ‖ SP-G → SP-B after SP-A → SP-C after SP-B → SP-F "
      "after SP-C; SP-H independent. Admission edits to `src/point/m1pos_case.cpp` serialise SP-A → SP-B → SP-C → SP-F.")
    a("")
    a("## Appendix A — gate audit (machine-derived)")
    a("")
    g = c["gate_audit"]
    a("- rows emitted by `evaluate_gate`: " + ", ".join(f"`{x}`" for x in g["emitted_rows"]))
    a("- emitted only when non-zero: " + ", ".join(f"`{x}`" for x in g["row_if_nonzero"]))
    a("- options with neither a gate row nor a slice-predicate mention (review for admission holes): " +
      (", ".join(f"`{x}`" for x in g["unguarded"]) or "none") +
      " — `OFFSRC` is only tested in `SwanCompUnstruc.ftn90` / `swanmain.ftn` (unstructured sweep count); `OFF SOURCES` "
      "zeroes every source switch, so structured solves stay gated by those rows.")
    a("")
    a(APPENDIX_B.rstrip("\n"))
    return "\n".join(L) + "\n"


def render_json(census):
    return ev.dumps_strict(census, indent=1)


def check(root, census, errors):
    errs = list(errors)
    path = os.path.join(root, JSON_OUT)
    try:
        committed = ev.load_strict(path)
    except OSError as e:
        return errs + [f"{JSON_OUT}: unreadable ({e.strerror})"]
    except ev.EvidenceError as e:
        return errs + [f"{JSON_OUT}: not strict JSON ({e})"]
    if type(committed) is dict and type(committed.get("options")) is list:
        try:
            errs.extend("committed JSON: " + e for e in verify_cites(committed["options"], _all_lines(root)))
        except (KeyError, TypeError, ValueError, AttributeError) as e:
            errs.append(f"{JSON_OUT}: malformed option records ({type(e).__name__})")
    d = ev.diff_paths(committed, census, limit=10)
    if d:
        errs.append(f"{JSON_OUT} differs from the regenerated census at {', '.join(d)}")
    with open(path, "rb") as f:
        if f.read() != render_json(census).encode("utf-8"):
            errs.append(f"{JSON_OUT}: bytes are not the canonical rendering")
    try:
        with open(os.path.join(root, MD_OUT), "rb") as f:
            if f.read() != render_md(census).encode("utf-8"):
                errs.append(f"{MD_OUT} differs from the regenerated rendering")
    except OSError as e:
        errs.append(f"{MD_OUT}: unreadable ({e.strerror})")
    return errs


def _atomic_text(path, text):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--check", action="store_true")
    g.add_argument("--print", action="store_true")
    a = ap.parse_args(argv)
    root = os.path.abspath(a.root)
    try:
        census, errors = build(root)
    except (CensusError, OSError) as e:
        print(f"matrix_census FAIL: {e}")
        return 1
    if a.print:
        sys.stdout.write(render_json(census))
        return 1 if errors else 0
    if a.write:
        if errors:
            for e in errors:
                print("ERROR " + e)
            print(f"matrix_census FAIL: {len(errors)} error(s); nothing written")
            return 1
        ev.atomic_dump_json(census, os.path.join(root, JSON_OUT), indent=1)
        _atomic_text(os.path.join(root, MD_OUT), render_md(census))
        print(f"matrix_census WROTE {JSON_OUT} values={census['total_values']} counts={census['counts']}")
        return 0
    errs = check(root, census, errors)
    for e in errs:
        print("ERROR " + e)
    nc = sum(len(v["set"]) + len(v["test"]) + len(v["alias"]) for o in census["options"] for v in o["values"])
    if errs:
        print(f"matrix_census FAIL: {len(errs)} error(s)")
        return 1
    print(f"matrix_census PASS options={len(census['options'])} values={census['total_values']} cites={nc} "
          f"counts={census['counts']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
