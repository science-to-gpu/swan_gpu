#!/usr/bin/env python3
"""features.yaml rows == the status table compiled into the gate (src/abi/gate.cpp kRows), and the profile scope of
gpu-validated rows (lane m1b-admit-promote) is enforced in the code exactly as features.yaml declares it.

  check_features.py <repo root>     prints one JSON line; exit 0 only if every check below holds.
Checks:
  rows        the yaml rows (one flow mapping per line: "  - {id: ..., value: ..., status: ..., slice: ..., tests: [...]}")
              and the kRows initialisers of gate.cpp (parsed line by line: any other non-blank, non-// line inside
              kRows[] fails) are identical (id, value, status), non-empty, without duplicates.
  scope       when any row is gpu-validated: the yaml block `validated_scope:` exists with exactly
              fp_profile: strict, capped_profiles: [prod], a non-empty arch: sm_NN or a flow list [sm_NN, sm_MM, ...]
              (lane m2-promote-judge-fix: multi-arch validated scope; unique entries, at least one); gate.cpp holds the kValidatedCap block verbatim
              (prod or an unvalidated CUDA arch -> GpuImplemented, otherwise GpuValidated; #error without the
              SWG_VALIDATED_CUDA_ARCHS_OK define) as the ONLY SWG_FP_PROFILE_PROD conditional and the only two
              SWG_VALIDATED_CUDA_ARCHS_OK conditionals, and row_status maps every gpu-validated row through kValidatedCap
              (no other return of r.status). When CMakeLists.txt is present: its SWG_VALIDATED_CUDA_ARCHS default (a CMake
              list "NN;MM") equals the yaml arch list exactly (same entries, same order: sm_NN -> "NN"; exactly one default
              line) and SWG_VALIDATED_CUDA_ARCHS_OK is appended to SWG_DEFS exactly once.
The output names the validated arch list (validated_cuda_archs, e.g. ["61"]); a scorer pins the list it expects
(the default stays ["61"] until a manager DECISION ratifies another architecture).
  check_features.py --selftest [ROOT]  tamper probes of the multi-arch scope (configured list, + an unvalidated arch,
                                    mismatches, duplicates, malformed lists) on copies of ROOT's (default: this checkout's)
                                    features.yaml / gate.cpp / CMakeLists.txt; derived from the configured arch list (S1).
The effective table per profile is reported (strict / prod status counts). No yaml library is needed (none is
assumed on the host).
"""
import json, os, re, shutil, subprocess, sys, tempfile
_CHECKOUT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
if _CHECKOUT not in sys.path:
    sys.path.insert(0, _CHECKOUT)
from tests.lib import swg_evidence as E  # noqa: E402  (strict JSON of the selftest's own child outputs, E23 a)

STATUS = {"FeatureStatus::HostIo": "host-io", "FeatureStatus::CpuOnly": "cpu-only",
          "FeatureStatus::GpuImplemented": "gpu-implemented", "FeatureStatus::GpuValidated": "gpu-validated"}

# the profile cap of src/abi/gate.cpp, verbatim (whitespace-normalised per line)
# (lane m2-post29-debt, M1_PROMOTE_DECISION §6e: a cuda build of an architecture outside SWG_VALIDATED_CUDA_ARCHS caps like
# prod; a build without the SWG_VALIDATED_CUDA_ARCHS_OK define does not compile)
CAP_BLOCK = [
    "#if !defined(SWG_VALIDATED_CUDA_ARCHS_OK)",
    '#error "SWG_VALIDATED_CUDA_ARCHS_OK must be defined by CMakeLists.txt (validated CUDA arch scope, M1_PROMOTE_DECISION 6e)"',
    "#endif",
    "#if (defined(SWG_FP_PROFILE_PROD) && SWG_FP_PROFILE_PROD) || !SWG_VALIDATED_CUDA_ARCHS_OK",
    "constexpr FeatureStatus kValidatedCap = FeatureStatus::GpuImplemented;  // prod: V4-PROD not ratified; or unvalidated CUDA arch",
    "#else",
    "constexpr FeatureStatus kValidatedCap = FeatureStatus::GpuValidated;  // strict",
    "#endif",
]
# CMakeLists.txt: the validated arch list (default must equal features.yaml validated_scope.arch) and the define on SWG_DEFS
CMAKE_ARCHS = re.compile(r'^set\(SWG_VALIDATED_CUDA_ARCHS "([0-9;]+)" CACHE STRING ', re.M)
CMAKE_DEF = "list(APPEND SWG_DEFS SWG_VALIDATED_CUDA_ARCHS_OK=${SWG_VALIDATED_CUDA_ARCHS_OK})"
ROW_STATUS_RETURN = "if (id == r.id && value == r.value) return r.status == FeatureStatus::GpuValidated ? kValidatedCap : r.status;"
SCOPE_WANT = {"fp_profile": "strict", "capped_profiles": "[prod]"}


def norm(line):
    return re.sub(r"\s+", " ", line.strip())


def parse_scope(lines):
    """the top-level `validated_scope:` block -> {key: raw value} (None when absent; duplicate keys -> error)"""
    out, inside = None, False
    for ln in lines:
        if re.match(r"^validated_scope:\s*$", ln):
            if out is not None:
                raise ValueError("validated_scope declared twice")
            out, inside = {}, True
            continue
        if inside:
            if re.match(r"^\S", ln):
                inside = False
                continue
            if not ln.strip() or ln.strip().startswith("#"):
                continue
            m = re.match(r"^  ([a-z_]+):\s*(.*?)\s*$", ln)
            if not m:
                raise ValueError("unparsed validated_scope line: " + ln.strip())
            if m.group(1) in out:
                raise ValueError("duplicate validated_scope key " + m.group(1))
            out[m.group(1)] = m.group(2)
    return out


ARCH_RE = re.compile(r"sm_([0-9]+)")


def parse_arch_list(raw):
    """yaml validated_scope.arch -> list of arch numbers as strings (sm_61 -> ["61"]; [sm_61, sm_120] -> ["61", "120"]);
    None for anything else (empty, malformed entry, duplicate entry, empty list, nested list, trailing comma)."""
    if not isinstance(raw, str):
        return None
    raw = raw.strip()
    m = re.fullmatch(r"\[(.*)\]", raw)
    items = [x.strip() for x in m.group(1).split(",")] if m else [raw]
    out = []
    for it in items:
        a = ARCH_RE.fullmatch(it)
        if not a or a.group(1).startswith("0"):
            return None
        out.append(a.group(1))
    if not out or len(set(out)) != len(out):
        return None
    return out


def cmake_arch_list(raw):
    """CMake list "61;120" -> ["61", "120"]; None for an empty entry, a leading zero or a duplicate"""
    items = raw.split(";")
    if not items or any(not re.fullmatch(r"[1-9][0-9]*", x) for x in items) or len(set(items)) != len(items):
        return None
    return items


def main():
    if len(sys.argv) in (2, 3) and sys.argv[1] == "--selftest":
        return selftest(sys.argv[2] if len(sys.argv) == 3 else None)
    if len(sys.argv) != 2:
        print("usage: check_features.py <repo root> | --selftest", file=sys.stderr)
        return 2
    root = sys.argv[1]
    src = open(root + "/src/abi/gate.cpp").read()
    if src.count("const StatusRow kRows[] = {") != 1:
        print(json.dumps({"ok": False, "error": "gate.cpp: kRows[] must be declared exactly once"}))
        return 1
    body = src[src.index("const StatusRow kRows[] = {"):]
    body = body[:body.index("\n};")]
    code = []
    for line in body.splitlines()[1:]:  # line by line: anything that is not a row, blank or a // comment fails closed
        s = line.strip()
        if not s or s.startswith("//"):
            continue
        m = re.match(r'^\{"([^"]+)",\s*"([^"]+)",\s*(FeatureStatus::\w+)\},$', s)
        if not m or m.group(3) not in STATUS:
            print(json.dumps({"ok": False, "error": "unparsed kRows line: " + s}))
            return 1
        code.append((m.group(1), m.group(2), STATUS[m.group(3)]))
    code.sort()
    ylines = open(root + "/features.yaml").read().splitlines()
    rows, in_rows = [], False
    for line in ylines:
        if re.match(r"^rows:\s*$", line):
            in_rows = True
            continue
        if in_rows and re.match(r"^\S", line):
            in_rows = False
        if not in_rows or not line.strip() or line.strip().startswith("#"):
            continue
        m = re.match(r'^\s*-\s*\{id:\s*([^,]+),\s*value:\s*"?([^",]+)"?,\s*status:\s*([\w-]+),\s*slice:\s*([\w-]+),\s*tests:\s*\[([^\]]*)\]\}\s*$', line)
        if not m:
            print(json.dumps({"ok": False, "error": "unparsed row: " + line.strip()}))
            return 1
        rows.append((m.group(1).strip(), m.group(2).strip(), m.group(3)))
    rows.sort()
    dup = len(set((r[0], r[1]) for r in rows)) != len(rows)
    rows_ok = rows == code and len(rows) > 0 and not dup

    # ---- profile scope of gpu-validated rows
    errors = []
    any_validated = any(r[2] == "gpu-validated" for r in rows) or any(r[2] == "gpu-validated" for r in code)
    try:
        scope = parse_scope(ylines)
    except ValueError as ex:
        scope, errors = None, [str(ex)]
    src_lines = [norm(x) for x in src.splitlines()]
    cmake_path = root + "/CMakeLists.txt"  # absent in a scorer's two-file tamper copy: the cmake cross-check is reported
    cmake_src = open(cmake_path).read() if os.path.exists(cmake_path) else None
    cap_at = [i for i in range(len(src_lines)) if src_lines[i:i + len(CAP_BLOCK)] == [norm(x) for x in CAP_BLOCK]]
    prod_conds = [x for x in src_lines if "SWG_FP_PROFILE_PROD" in x and x.startswith("#")]
    arch_conds = [x for x in src_lines if "SWG_VALIDATED_CUDA_ARCHS_OK" in x and x.startswith("#") and not x.startswith("#error")]
    rs_body = src[src.index("FeatureStatus row_status("):]
    rs_body = rs_body[:rs_body.index("\n}\n")]
    rs_returns = [norm(x) for x in rs_body.splitlines() if "return" in x]
    if any_validated:
        if scope is None:
            errors.append("gpu-validated rows without a validated_scope block in features.yaml")
        elif {k: scope.get(k) for k in SCOPE_WANT} != SCOPE_WANT:
            errors.append("validated_scope must declare fp_profile: strict and capped_profiles: [prod], got %r" % scope)
        elif parse_arch_list(scope.get("arch")) is None:
            errors.append("validated_scope must declare a non-empty arch (sm_NN or [sm_NN, ...], unique), got %r" % scope.get("arch"))
        if len(cap_at) != 1:
            errors.append("gate.cpp: the kValidatedCap block must appear exactly once verbatim (found %d)" % len(cap_at))
        if len(prod_conds) != 1:
            errors.append("gate.cpp: SWG_FP_PROFILE_PROD must appear in exactly one preprocessor conditional (found %d)" % len(prod_conds))
        if len(arch_conds) != 2:
            errors.append("gate.cpp: SWG_VALIDATED_CUDA_ARCHS_OK must appear in exactly two preprocessor conditionals (found %d)" % len(arch_conds))
        if cmake_src is not None:
            m = CMAKE_ARCHS.findall(cmake_src)
            want = parse_arch_list((scope or {}).get("arch"))
            got = cmake_arch_list(m[0]) if len(m) == 1 else None
            if not (want is not None and got is not None and got == want
                    and cmake_src.count("set(SWG_VALIDATED_CUDA_ARCHS ") == 1):
                errors.append("CMakeLists.txt: SWG_VALIDATED_CUDA_ARCHS default must be exactly the features.yaml arch list %r, got %r"
                              % (want, m))
            if cmake_src.count(CMAKE_DEF) != 1:
                errors.append("CMakeLists.txt: SWG_VALIDATED_CUDA_ARCHS_OK must be appended to SWG_DEFS exactly once")
        if rs_returns != [norm(ROW_STATUS_RETURN), "return FeatureStatus::CpuOnly;"]:
            errors.append("gate.cpp: row_status must map gpu-validated rows through kValidatedCap only, got %r" % rs_returns)
    cap_prod = "gpu-implemented"
    eff = {"strict": [r[2] for r in rows],
           "prod": [(cap_prod if r[2] == "gpu-validated" else r[2]) for r in rows],
           "strict_unvalidated_arch": [(cap_prod if r[2] == "gpu-validated" else r[2]) for r in rows]}
    ok = rows_ok and not errors
    print(json.dumps({"ok": ok, "yaml_rows": len(rows), "code_rows": len(code), "duplicates": dup,
                      "only_yaml": [r for r in rows if r not in code], "only_code": [r for r in code if r not in rows],
                      "status_counts": {s: sum(r[2] == s for r in rows) for s in sorted(set(r[2] for r in rows))},
                      "effective_status_counts": {p: {s: v.count(s) for s in sorted(set(v))} for p, v in eff.items()},
                      "validated_scope": scope, "validated_cuda_archs": parse_arch_list((scope or {}).get("arch")),
                      "cmake_checked": cmake_src is not None, "scope_errors": errors}))
    return 0 if ok else 1


UNVALIDATED_PROBE_ARCHS = ("90", "89", "86")  # an arch never in the configured list: the must-fail / extra-arch probes


def selftest(here=None):
    """multi-arch scope probes on copies of this checkout's three files; every probe has a positive control.
    S1 (Review #5): the probes are derived from the CONFIGURED validated arch list (features.yaml validated_scope.arch ==
    CMakeLists.txt SWG_VALIDATED_CUDA_ARCHS, e.g. ["61"] today or ["61", "120"] after a promotion commit), so a promotion
    tree passes; the extra / foreign arch of every mutant is one that is NOT in the configured list (90, else 89 / 86)."""
    here = here or os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
    y0 = open(os.path.join(here, "features.yaml")).read()
    g0 = open(os.path.join(here, "src", "abi", "gate.cpp")).read()
    c0 = open(os.path.join(here, "CMakeLists.txt")).read()
    yl = re.findall(r"(?m)^  arch: (.*)$", y0)
    cl = CMAKE_ARCHS.findall(c0)
    base = parse_arch_list(yl[0]) if len(yl) == 1 else None
    if base is None or len(cl) != 1 or cmake_arch_list(cl[0]) != base:
        print(json.dumps({"selftest": False, "error": "base files do not hold one consistent validated arch scope",
                          "yaml_arch": yl, "cmake_archs": cl}))
        return 1
    ya = "  arch: %s\n" % yl[0]
    ca = 'set(SWG_VALIDATED_CUDA_ARCHS "%s" CACHE STRING ' % cl[0]
    x = next(v for v in UNVALIDATED_PROBE_ARCHS if v not in base)   # an unvalidated arch
    wrong = next(v for v in ("75", "70", "80") if v not in base)

    def ylist(archs, sep=", "):
        return "[" + sep.join("sm_" + v for v in archs) + "]"

    def arch(y=None, c=None):
        return (y0 if y is None else y0.replace(ya, "  arch: %s\n" % y),
                c0 if c is None else c0.replace(ca, 'set(SWG_VALIDATED_CUDA_ARCHS "%s" CACHE STRING ' % c))
    bc, bx = ";".join(base), base + [x]
    accept = {"default": arch(), "plus_unvalidated_both": arch(ylist(bx), ";".join(bx)),
              "plus_unvalidated_nospace": arch(ylist(bx, ","), ";".join(bx)), "single_list": arch(ylist(base[:1]), base[0]),
              "only_unvalidated": arch("sm_" + x, x)}
    reject = {"yaml_extra_cmake_base": arch(ylist(bx), bc), "yaml_base_cmake_extra": arch(None, ";".join(bx)),
              "order_differs": arch(ylist(bx[::-1]), ";".join(bx)), "yaml_dup": arch(ylist(base + base[:1]), ";".join(base + base[:1])),
              "cmake_dup": arch(ylist(bx), ";".join(bx + base[:1])), "empty_list": arch("[]", bc),
              "trailing_comma": arch("[%s, ]" % ", ".join("sm_" + v for v in base), bc),
              "bad_entry": arch("[%s, %s]" % (", ".join("sm_" + v for v in base), x), ";".join(bx)),
              "sm_suffix": arch("sm_%sa" % base[0], base[0]), "leading_zero": arch("sm_0" + base[0], "0" + base[0]),
              "cmake_empty_entry": arch(None, bc + ";"), "cmake_wrong_arch": arch(None, wrong), "nested": arch("[%s]" % ylist(base), bc),
              "second_cmake_default": (y0, c0.replace(ca, 'set(SWG_VALIDATED_CUDA_ARCHS "%s" CACHE STRING "x")\n' % ";".join(bx) + ca, 1)),
              "no_ok_define": (y0, c0.replace("list(APPEND SWG_DEFS SWG_VALIDATED_CUDA_ARCHS_OK=${SWG_VALIDATED_CUDA_ARCHS_OK})", ""))}
    res, bad = {}, []
    with tempfile.TemporaryDirectory(prefix="cf_selftest_") as tmp:
        for k, (y, c) in list(accept.items()) + list(reject.items()):
            d = os.path.join(tmp, k)
            os.makedirs(os.path.join(d, "src", "abi"))
            for rel, txt in (("features.yaml", y), (os.path.join("src", "abi", "gate.cpp"), g0), ("CMakeLists.txt", c)):
                with open(os.path.join(d, rel), "w") as f:
                    f.write(txt)
            p = subprocess.run([sys.executable, "-I", os.path.realpath(__file__), d], stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, timeout=60)
            try:
                out = E.loads_strict(p.stdout.strip().splitlines()[-1])
            except (ValueError, IndexError):
                out = {}
            res[k] = {"rc": p.returncode, "archs": out.get("validated_cuda_archs")}
            want_ok = k in accept
            if (p.returncode == 0) != want_ok or (want_ok and out.get("ok") is not True):
                bad.append(k)
            shutil.rmtree(d)
    unchanged = [k for k, (y, c) in list(reject.items()) + [(k, v) for k, v in accept.items() if k != "default"] if y == y0 and c == c0]
    expect_archs = {"default": base, "plus_unvalidated_both": bx, "plus_unvalidated_nospace": bx,
                    "single_list": base[:1], "only_unvalidated": [x]}
    wrong_archs = [k for k, v in expect_archs.items() if res[k]["archs"] != v]
    ok = not bad and not unchanged and not wrong_archs
    print(json.dumps({"selftest": ok, "probes": len(res), "configured_archs": base, "unvalidated_probe_arch": x,
                      "accepted_reject_or_rejected_accept": bad, "unchanged_tamper": unchanged, "wrong_archs": wrong_archs}))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
