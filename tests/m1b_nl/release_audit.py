"""Release-DSO isolation audit of lane m1b-nl-triad (r1, manager scope decision L0149, ADR-0006 §4).

  release_audit.py <root> <build_dir> <out.json> [<installed_lib_dir>]

For build/<preset>/libswg_host.so (strict) and libswg_host_prod.so (prod), and the same two DSOs of the relocatable
runtime (scripts/install_runtime.sh <build> <prefix>, <prefix>/lib) that the hosted refusal runs actually load:
  * the dynamic export set (nm -D --defined-only, version suffix dropped) equals the global list of src/abi/swg.map
    exactly (plus the version node SWG_1), nothing more and nothing less;
  * zero NL/triad names in the full symbol table, the dynamic table, the strings and the device ELF function names
    (cuobjdump -res-usage / -elf); the device code is native (>= 1 ELF, 0 PTX).
Positive control (deletion sensitivity): the same NL pattern MUST match the NL test binaries build/<preset>/nl_v0 and
nl_v0_prod (their NlV0PointFn kernels) — a pattern that finds nothing anywhere proves nothing.
Exit 0 = isolated, 1 = violation, 2 = tool/usage error. Writes the JSON in every case.
"""
import json
import os
import re
import subprocess
import sys

NL = re.compile(r"(?i)(nlv0|nl_v0|snl2|swsnl|swlta|swdcta|sdcta|fac3ww|fac4ww|qtri[12]|qtl2|nl_point|nl_tables|"
                r"nonlinear|triad_|_triad|dcta_|lta_idw|ursell_ge)")


def run(cmd):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace")
    return p.returncode, p.stdout, p.stderr


def swg_map(root):
    txt = open(os.path.join(root, "src", "abi", "swg.map")).read()
    txt = re.sub(r"/\*.*?\*/", "", txt, flags=re.S)
    g = re.search(r"global:(.*?)local:", txt, flags=re.S)
    if not g:
        raise ValueError("swg.map: no global/local section")
    return sorted(s.strip() for s in g.group(1).replace("\n", " ").split(";") if s.strip())


def nl_hits(text):
    return sorted({m.group(0) for m in NL.finditer(text)})


def audit_dso(path, cuobj, want):
    d = {"path": path, "exists": os.path.isfile(path), "problems": []}
    if not d["exists"]:
        d["problems"].append("missing")
        return d
    rc, out, err = run(["nm", "-D", "--defined-only", path])
    if rc != 0:
        d["problems"].append("nm -D rc=%d %s" % (rc, err[:200]))
    exp = sorted({ln.split()[-1].split("@")[0] for ln in out.splitlines() if ln.strip()})
    d["exports"] = exp
    want_all = sorted(set(want) | {"SWG_1"})
    if exp != want_all:
        d["problems"].append("export set differs from swg.map: extra %s missing %s" %
                             (sorted(set(exp) - set(want_all)), sorted(set(want_all) - set(exp))))
    rc2, symtab, _ = run(["nm", "-a", path])  # full static table ('no symbols' when stripped: rc 0, empty)
    d["symtab_symbols"] = len(symtab.splitlines())
    _, strs, _ = run(["strings", "-a", "-n", "4", path])
    d["nl_hits_symtab"] = nl_hits(symtab)
    d["nl_hits_dynsym"] = nl_hits(out)
    d["nl_hits_strings"] = nl_hits(strs)
    if cuobj:
        rcr, res, _ = run([cuobj, "-res-usage", path])
        rce, elf, _ = run([cuobj, "-lelf", path])
        _, ptx, _ = run([cuobj, "-lptx", path])
        kern = [m.group(1) for m in re.finditer(r"Function ([^\s:]+):", res)]
        d["device_functions"] = len(kern)
        d["device_elf_files"] = sum(1 for ln in elf.splitlines() if re.match(r"^ELF file\s+\d+:", ln))
        d["device_ptx_files"] = sum(1 for ln in ptx.splitlines() if re.match(r"^PTX file\s+\d+:", ln))
        d["nl_hits_device"] = nl_hits("\n".join(kern))
        if rcr != 0 or rce != 0 or d["device_elf_files"] < 1 or not kern:
            d["problems"].append("no native device code readable (res-usage rc=%d, lelf rc=%d, elf=%d, functions=%d)"
                                 % (rcr, rce, d["device_elf_files"], len(kern)))
        if d["device_ptx_files"] != 0:
            d["problems"].append("PTX present")
    else:
        d["nl_hits_device"] = []
    for k in ("nl_hits_symtab", "nl_hits_dynsym", "nl_hits_strings", "nl_hits_device"):
        if d[k]:
            d["problems"].append("%s: %s" % (k, d[k][:10]))
    return d


def control(path, cuobj):
    """positive control: the NL pattern must find the NL kernels of a test binary"""
    c = {"path": path, "exists": os.path.isfile(path)}
    if not c["exists"]:
        c["hits"] = []
        return c
    _, symtab, _ = run(["nm", "-a", "-C", path])
    hits = nl_hits(symtab)
    if cuobj:
        _, res, _ = run([cuobj, "-res-usage", path])
        hits += nl_hits("\n".join(m.group(1) for m in re.finditer(r"Function ([^\s:]+):", res)))
    c["hits"] = sorted(set(hits))
    return c


def main(root, bdir, out_json, libdir=None):
    doc = {"tool": "release_audit.py", "root": root, "build": bdir, "problems": []}
    try:
        want = swg_map(root)
    except Exception as e:  # unreadable map = tool error
        doc["problems"].append("swg.map: %s" % e)
        doc["ok"] = False
        json.dump(doc, open(out_json, "w"), indent=1)
        return 2
    doc["swg_map_globals"] = want
    cuobj = None
    try:
        nvcc = subprocess.run(["which", "nvcc"], stdout=subprocess.PIPE, text=True).stdout.strip()
        cand = os.path.join(os.path.dirname(nvcc), "cuobjdump") if nvcc else ""
        cuobj = cand if cand and os.path.isfile(cand) else None
    except Exception:
        cuobj = None
    doc["cuobjdump"] = cuobj
    if cuobj is None:
        doc["problems"].append("cuobjdump not found (cuda toolchain required)")
    doc["dsos"] = {"build/" + n: audit_dso(os.path.join(bdir, n), cuobj, want) for n in ("libswg_host.so", "libswg_host_prod.so")}
    if libdir:
        doc["dsos"].update({"installed/" + n: audit_dso(os.path.join(libdir, n), cuobj, want)
                            for n in ("libswg_host.so", "libswg_host_prod.so")})
    doc["controls"] = {n: control(os.path.join(bdir, n), cuobj) for n in ("nl_v0", "nl_v0_prod")}
    for n, d in doc["dsos"].items():
        doc["problems"] += ["%s: %s" % (n, p) for p in d["problems"]]
    for n, c in doc["controls"].items():
        if not c["exists"] or not any("nlv0" in h.lower() for h in c["hits"]):
            doc["problems"].append("positive control %s: NL pattern found no NL kernel (%s)" % (n, c["hits"][:5]))
    doc["ok"] = not doc["problems"]
    with open(out_json, "w") as f:
        json.dump(doc, f, indent=1)
        f.write("\n")
    print(json.dumps({"ok": doc["ok"], "problems": doc["problems"][:10]}))
    return 0 if doc["ok"] else 1


if __name__ == "__main__":
    if len(sys.argv) not in (4, 5):
        print(__doc__, file=sys.stderr)
        sys.exit(2)
    sys.exit(main(*sys.argv[1:]))
