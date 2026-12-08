#!/usr/bin/env python3
"""Import check of the lane's Python tools (rule L0049): a tool may import only what the toolchain of scripts/host.sh
provides - the standard library, numpy, and modules of the repository.  Run by the gate before anything starts.

  check_imports.py [--out JSON] [--selftest]

Every `import` / `from … import` statement of every .py file under oracle/tools, tools/swgio, tools/audit,
tools/swgcmp and tests/oracle is read from the syntax tree (also the ones inside functions, which a start-up test
would not reach) and its top-level module must be (a) part of the standard library of the running interpreter,
(b) in ALLOWED_THIRD_PARTY and importable here, or (c) a module or package of the repository found beside the
importing file or in a tool directory.  Anything else fails with file and line.  Relative imports are local by
definition.  --selftest: a file importing an unknown module (inside a function) and one importing an importable but
not allowed third-party module must both be rejected.
"""
import ast, importlib.util, json, os, sys, tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TOOL_DIRS = ("oracle/tools", "tools/swgio", "tools/audit", "tools/swgcmp", "tests/oracle")
LOCAL_ROOTS = ("oracle/tools", "tools", "tests/oracle")       # directories the tools put on sys.path
ALLOWED_THIRD_PARTY = ("numpy",)                                # what scripts/host.sh's toolchain provides beyond the stdlib


def files(dirs):
    out = []
    for d in dirs:
        for base, _, names in os.walk(os.path.join(ROOT, d)):
            out += [os.path.join(base, n) for n in sorted(names) if n.endswith(".py")]
    return sorted(out)


def imports(path):
    tree = ast.parse(open(path, encoding="utf-8").read(), path)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                yield a.name.split(".")[0], node.lineno
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            yield node.module.split(".")[0], node.lineno


def is_local(mod, path, roots):
    for d in [os.path.dirname(path)] + [os.path.join(ROOT, r) for r in roots]:
        if os.path.isfile(os.path.join(d, mod + ".py")) or os.path.isfile(os.path.join(d, mod, "__init__.py")):
            return True
    return False


def check(paths, roots=LOCAL_ROOTS):
    bad, used = [], {}
    for p in paths:
        for mod, line in imports(p):
            if mod in sys.stdlib_module_names:
                kind = "stdlib"
            elif is_local(mod, p, roots):
                kind = "repository"
            elif mod in ALLOWED_THIRD_PARTY and importlib.util.find_spec(mod) is not None:
                kind = "toolchain"
            else:
                kind = None
                why = "not in the toolchain" if importlib.util.find_spec(mod) is None else "importable here but not allowed (not part of the toolchain contract)"
                bad.append({"file": os.path.relpath(p, ROOT) if p.startswith(ROOT) else p, "line": line, "module": mod, "why": why})
            if kind in ("toolchain",):
                used.setdefault(mod, 0)
                used[mod] += 1
    return bad, used


def selftest():
    res = []
    with tempfile.TemporaryDirectory(prefix="swg_imports_") as tmp:
        a = os.path.join(tmp, "a.py")
        open(a, "w").write("import os\ndef f():\n    import swg_no_such_module_xyz\n")
        bad, _ = check([a])
        res.append(("an import of an unknown module inside a function is rejected", [b["module"] for b in bad] == ["swg_no_such_module_xyz"]))
        site = os.path.join(tmp, "site")                    # an installed third-party module that IS importable here
        os.mkdir(site)
        open(os.path.join(site, "swg_fake_third_party.py"), "w").write("x = 1\n")
        sys.path.insert(0, site)
        importlib.invalidate_caches()
        try:
            b_ = os.path.join(tmp, "b.py")
            open(b_, "w").write("import numpy as np\nfrom swg_fake_third_party import x\nimport json, a\n")
            bad, used = check([b_])
            res.append(("an importable module outside the toolchain contract is rejected; numpy, stdlib and a sibling module pass",
                        [b["module"] for b in bad] == ["swg_fake_third_party"] and "allowed" in bad[0]["why"] and used == {"numpy": 1}))
        finally:
            sys.path.remove(site)
    return res


def main():
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
    paths = files(TOOL_DIRS)
    bad, used = check(paths)
    st = selftest() if "--selftest" in sys.argv else None
    doc = {"interpreter": sys.executable, "python": sys.version.split()[0], "files": len(paths), "directories": list(TOOL_DIRS),
           "allowed_third_party": list(ALLOWED_THIRD_PARTY),
           "third_party_versions": {m: getattr(__import__(m), "__version__", None) for m in used},
           "third_party_import_statements": used, "violations": bad,
           "selftest": None if st is None else [{"check": c, "ok": ok} for c, ok in st],
           "pass": not bad and (st is None or all(ok for _, ok in st))}
    if out:
        with open(out, "w") as f:
            json.dump(doc, f, indent=1)
            f.write("\n")
    for b in bad:
        print(f"[imports] {b['file']}:{b['line']}: import {b['module']} - {b['why']}")
    for c, ok in st or []:
        print(f"[imports] selftest {'ok  ' if ok else 'FAIL'} {c}")
    print(f"[imports] {'OK' if doc['pass'] else 'FAIL'}: {len(paths)} files, third party used: {doc['third_party_versions']}, violations: {len(bad)}")
    return 0 if doc["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
