#!/usr/bin/env python3
"""features.yaml rows == the status table compiled into the gate (src/abi/gate.cpp kRows), and the profile scope of
gpu-validated rows (lane m1b-admit-promote) is enforced in the code exactly as features.yaml declares it.

  check_features.py <repo root>     prints one JSON line; exit 0 only if every check below holds.
Checks:
  rows        the yaml rows (one flow mapping per line: "  - {id: ..., value: ..., status: ..., slice: ..., tests: [...]}")
              and the kRows initialisers of gate.cpp (parsed line by line: any other non-blank, non-// line inside
              kRows[] fails) are identical (id, value, status), non-empty, without duplicates.
  scope       when any row is gpu-validated: the yaml block `validated_scope:` exists with exactly
              fp_profile: strict, capped_profiles: [prod], a non-empty arch: sm_NN; gate.cpp holds the kValidatedCap block verbatim
              (prod or an unvalidated CUDA arch -> GpuImplemented, otherwise GpuValidated; #error without the
              SWG_VALIDATED_CUDA_ARCHS_OK define) as the ONLY SWG_FP_PROFILE_PROD conditional and the only two
              SWG_VALIDATED_CUDA_ARCHS_OK conditionals, and row_status maps every gpu-validated row through kValidatedCap
              (no other return of r.status). When CMakeLists.txt is present: its SWG_VALIDATED_CUDA_ARCHS default equals
              the yaml arch (sm_NN -> "NN") and SWG_VALIDATED_CUDA_ARCHS_OK is appended to SWG_DEFS exactly once.
The effective table per profile is reported (strict / prod status counts). No yaml library is needed (none is
assumed on the host).
"""
import json, os, re, sys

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


def main():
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
        elif not re.fullmatch(r"sm_[0-9]+", scope.get("arch") or ""):
            errors.append("validated_scope must declare a non-empty arch (sm_NN), got %r" % scope.get("arch"))
        if len(cap_at) != 1:
            errors.append("gate.cpp: the kValidatedCap block must appear exactly once verbatim (found %d)" % len(cap_at))
        if len(prod_conds) != 1:
            errors.append("gate.cpp: SWG_FP_PROFILE_PROD must appear in exactly one preprocessor conditional (found %d)" % len(prod_conds))
        if len(arch_conds) != 2:
            errors.append("gate.cpp: SWG_VALIDATED_CUDA_ARCHS_OK must appear in exactly two preprocessor conditionals (found %d)" % len(arch_conds))
        if cmake_src is not None:
            m = CMAKE_ARCHS.findall(cmake_src)
            want_arch = (scope or {}).get("arch") or ""
            if not (want_arch.startswith("sm_") and len(m) == 1 and m[0].split(";") == [want_arch[3:]]):
                errors.append("CMakeLists.txt: SWG_VALIDATED_CUDA_ARCHS default must be exactly the features.yaml arch %r, got %r" % (want_arch, m))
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
                      "validated_scope": scope, "cmake_checked": cmake_src is not None, "scope_errors": errors}))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
