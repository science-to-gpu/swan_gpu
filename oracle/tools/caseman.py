#!/usr/bin/env python3
"""Suite manifest helper (used by scripts/run_case.sh and scripts/gate_m0_oracle.sh).

  caseman.py list                          names of all suite cases
  caseman.py stage  <case> <rundir>        copy deck -> INPUT and inputs (sha256 verified) into a fresh dir
  caseman.py record <case> <variant> <rundir> <wall_s> <rc>   write <rundir>/run.json (outputs hashed, PRINT parsed)
  caseman.py adopt  <case> <rundir> [--reproduced-from <crosshost.json>]
                                           record a serial run as the producer of the manifest's reference.  A
                                           manifest that already has a reference is NEVER changed in content: every
                                           output hash, the iteration count and the parsed options must be equal,
                                           else the command refuses (a changed reference is a fixture change).  A
                                           producer with another executable needs the cross-host proof
                                           (oracle/tools/crosshost.py) that names both executables; the earlier
                                           producer stays in the manifest as reference.reproduced_from
  caseman.py scratch [case ...]            estimated scratch (MiB) a case holds at once in the gate (for scheduling)
  caseman.py freeze <case>                 freeze derived inputs from the serial run of the producing case
  caseman.py get <case> <key>              print one manifest value (e.g. timeout_s)
"""
import hashlib, json, os, re, shutil, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hostcfg  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def run_root():
    """Default run root: $SWG_RUN_ROOT, else $SWG_DATA/m0-oracle/runs (scripts/host.sh)."""
    return os.environ.get("SWG_RUN_ROOT") or hostcfg.data("m0-oracle", "runs")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def cases():
    d = os.path.join(ROOT, "tests", "cases")
    return sorted(c for c in os.listdir(d) if os.path.exists(os.path.join(d, c, "case.json")))


def manifest(case):
    with open(os.path.join(ROOT, "tests", "cases", case, "case.json")) as f:
        return json.load(f)


def save_manifest(case, m):
    with open(os.path.join(ROOT, "tests", "cases", case, "case.json"), "w") as f:
        json.dump(m, f, indent=1)
        f.write("\n")


def src_path(ent):
    """Input location: "$SWG_DATA/cases/…" (large inputs outside git, host data directory) or relative to the checkout."""
    p = hostcfg.expand(ent["src"])
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


def stage(case, rundir):
    m = manifest(case)
    if os.path.exists(rundir) and os.listdir(rundir):
        sys.exit(f"[caseman] run directory not empty: {rundir} (SWAN appends to existing files; use a fresh one)")
    os.makedirs(rundir, exist_ok=True)
    deck = os.path.join(ROOT, "tests", "cases", case, m["deck"])
    if sha(deck) != m["deck_sha256"]:
        sys.exit(f"[caseman] deck hash mismatch for {case}")
    shutil.copyfile(deck, os.path.join(rundir, "INPUT"))
    for ent in m["inputs"]:
        p = src_path(ent)
        if ent.get("sha256") is None or not os.path.exists(p):
            sys.exit(f"[caseman] {case}: input {ent['name']} missing/unfrozen "
                     f"(derived inputs: run the producing case on serial, then `caseman.py freeze {case}`)")
        if sha(p) != ent["sha256"]:
            sys.exit(f"[caseman] {case}: input {ent['name']} sha256 mismatch")
        shutil.copyfile(p, os.path.join(rundir, ent["name"]))
    with open(os.path.join(rundir, ".swg_staged"), "w") as f:
        f.write("\n".join(["INPUT"] + [e["name"] for e in m["inputs"]]) + "\n")


NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[EeDd][-+]?\d+)?"


def parse_print(path):
    """Effective options as SWAN prints them in the 'COMPUTATIONAL PART' block, plus the iteration log."""
    opts, text_flags, log = {}, [], []
    if not os.path.exists(path):
        return {"effective_options": {}, "flags": [], "iterations": None, "accuracy_log": [], "severe_errors": None}
    txt = open(path, errors="replace").read()
    start = txt.find("COMPUTATIONAL PART OF SWAN")
    body = txt[start:] if start >= 0 else ""
    first_blank_after_opts = re.search(r"\n\s*(?:-{20,}|iteration\s+\d+)", body[80:])
    block = body[: 80 + first_blank_after_opts.start()] if first_blank_after_opts else body
    for line in block.splitlines():
        if ":" in line:
            rhs = line.split(":", 1)[1]
            toks = rhs.split()
            i = 0
            while i + 1 < len(toks):
                if re.fullmatch(NUM, toks[i + 1]) and not re.fullmatch(NUM, toks[i]):
                    v = toks[i + 1]
                    val = int(v) if re.fullmatch(r"[-+]?\d+", v) else float(v.replace("D", "E").replace("d", "e"))
                    key = toks[i]
                    if key in opts and opts[key] != val:
                        k2, n = key, 2
                        while f"{k2}#{n}" in opts:
                            n += 1
                        key = f"{k2}#{n}"
                    opts[key] = val
                    i += 2
                else:
                    i += 1
        else:
            s = line.strip()
            if s and not s.startswith("-") and "COMPUTATIONAL PART" not in s:
                text_flags.append(s)
    iters = [int(x) for x in re.findall(r"^\s*iteration\s+(\d+)", body, flags=re.M)]
    for mm in re.finditer(r"accuracy OK in\s+(" + NUM + r")\s*% of (?:wet grid points|active vertices)\s*\(\s*(" + NUM + r")", body):
        log.append([float(mm.group(1)), float(mm.group(2))])
    first_guess = [dict(zip(("IWIND", "IWCAP", "IQUAD"), map(int, mm.groups())))
                   for mm in re.finditer(r"IWIND\s+(\d+)\s+IWCAP\s+(\d+)\s+IQUAD\s+(\d+)", body)]
    sev = len(re.findall(r"(?:Severe error|Terminating error)", txt))
    for key, pat in (("NVERTS", r"Number of vertices\s*=\s*(\d+)"), ("NCELLS", r"Number of cells\s*=\s*(\d+)"),
                     ("NFACES", r"Number of faces\s*=\s*(\d+)")):
        mm = re.search(pat, txt)
        if mm:
            opts[key] = int(mm.group(1))
    return {"effective_options": opts, "flags": text_flags, "iterations": max(iters) if iters else None,
            "accuracy_log": log, "iteration_option_switch": first_guess, "severe_errors": sev,
            "warnings": len(re.findall(r"\*\* Warning", txt))}


def pinned_exe():
    """sha256 of the reference executable pinned by the manager (cmake/oracle_pin.txt), None if there is no pin.

    The case manifests name the executable that PRODUCED their reference hashes (reference.exe_sha256).  A serial
    build of another host / compiler build is a reference only as the pinned one, and only because its outputs equal
    the manifest hashes byte for byte (gate criterion 1; cross-host proof oracle/tools/crosshost.py)."""
    p = os.path.join(ROOT, "cmake", "oracle_pin.txt")
    if os.path.exists(p):
        for line in open(p):
            if line.startswith("exe_sha256:"):
                return line.split(":", 1)[1].strip()
    return None


def fingerprint(variant):
    p = os.path.join(ROOT, "oracle", "build", f"{variant}.fingerprint")
    fp = {}
    if os.path.exists(p):
        for line in open(p):
            if ":" in line:
                k, v = line.split(":", 1)
                fp[k.strip()] = v.strip()
    return fp


def record(case, variant, rundir, wall, rc):
    m = manifest(case)
    staged = set(open(os.path.join(rundir, ".swg_staged")).read().split())
    skip = staged | {".swg_staged", "run.json", "console.log"}
    outs = {}
    for f in sorted(os.listdir(rundir)):
        p = os.path.join(rundir, f)
        if f in skip or not os.path.isfile(p) or f.endswith(".swgsp") or f.startswith("swg_audit"):
            continue
        outs[f] = {"sha256": sha(p), "bytes": os.path.getsize(p)}
    pr = parse_print(os.path.join(rundir, "PRINT"))
    exe = os.path.join(ROOT, "oracle", "build", variant, "swan.exe")
    norm_end = os.path.exists(os.path.join(rundir, "norm_end"))
    errfile = os.path.join(rundir, "Errfile")
    run = {
        "case": case, "variant": variant, "rundir": rundir,
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "exe_sha256": sha(exe) if os.path.exists(exe) else None,
        "fingerprint": fingerprint(variant),
        "deck_sha256": m["deck_sha256"],
        "wall_s": round(float(wall), 3), "exit_code": int(rc),
        "norm_end": norm_end,
        "errfile_bytes": os.path.getsize(errfile) if os.path.exists(errfile) else 0,
        "env": {k: v for k, v in sorted(os.environ.items()) if k.startswith("SWG_")},
        "host": {"cpus": os.environ.get("SWG_CPUS", ""), "nice": 19, **hostcfg.host_info()},
        "outputs": outs,
    }
    run.update(pr)
    o = pr["effective_options"]
    run["grid"] = {k.lower(): o[k] for k in ("MXC", "MYC", "MCGRD", "NVERTS", "NCELLS", "MSC", "MDC") if k in o}
    run["grid"]["type"] = m["kind"]
    sp = [f for f in os.listdir(rundir) if f.endswith(".swgsp")]
    run["savepoint_files"] = {f: os.path.getsize(os.path.join(rundir, f)) for f in sp}
    ok = (int(rc) == 0) and norm_end and (pr["severe_errors"] == 0) and all(
        b in outs for b in m["bit_preserving_outputs"])
    run["status"] = "ok" if ok else "failed"
    with open(os.path.join(rundir, "run.json"), "w") as f:
        json.dump(run, f, indent=1)
        f.write("\n")
    print(f"[run_case] {case} {variant}: status={run['status']} wall={run['wall_s']}s "
          f"iterations={run['iterations']} outputs={len(outs)} -> {rundir}/run.json")
    return 0 if ok else 1


def adopt(case, rundir, proof_path=None):
    run = json.load(open(os.path.join(rundir, "run.json")))
    if run["variant"] != "serial" or run["status"] != "ok":
        sys.exit("[caseman] adopt needs an ok run of the serial oracle")
    m = manifest(case)
    measured = {"grid": run["grid"], "effective_options": run["effective_options"], "flags": run["flags"],
                "iteration_option_switch": run.get("iteration_option_switch", []), "iterations": run["iterations"],
                "accuracy_log_last": run["accuracy_log"][-1] if run["accuracy_log"] else None}
    outputs = {k: v["sha256"] for k, v in run["outputs"].items() if k not in m["volatile_outputs"]}
    old = m.get("reference") or {}
    reproduced_from = old.get("reproduced_from")
    if old.get("outputs"):
        # the manifest has a reference: this run may become its recorded producer, it may not change it
        diff = [k for k, v in measured.items() if m.get(k) != v]
        diff += ["output " + f for f in sorted(set(old["outputs"]) | set(outputs)) if old["outputs"].get(f) != outputs.get(f)]
        if diff:
            sys.exit(f"[caseman] adopt REFUSED for {case}: the run differs from the manifest in {diff} - a changed "
                     "reference is a fixture change (manager decision), nothing written")
        if old["exe_sha256"] != run["exe_sha256"]:
            if not proof_path:
                sys.exit(f"[caseman] adopt REFUSED for {case}: another executable ({run['exe_sha256'][:8]}… instead of "
                         f"{old['exe_sha256'][:8]}…) needs --reproduced-from <crosshost.json>")
            proof = json.load(open(proof_path))
            row = proof.get("per_case", {}).get(case, {})
            if not (proof.get("verdict") == "IDENTICAL" and row.get("equal") and proof.get("old_exe_sha256") == [old["exe_sha256"]]
                    and proof.get("new_exe_sha256") == [run["exe_sha256"]]):
                sys.exit(f"[caseman] adopt REFUSED for {case}: {proof_path} is not a proof IDENTICAL for this case between "
                         "the manifest's producer and the executable of this run")
            rel = os.path.relpath(os.path.abspath(proof_path), ROOT)
            reproduced_from = {
                "exe_sha256": old["exe_sha256"], "host": proof.get("old"), "utc": old.get("utc"), "wall_s": old.get("wall_s"),
                "label": old.get("label"),
                "note": "this executable produced the output hashes first; the present producer reproduces every output "
                        "file byte for byte (PRINT: rule L0012)",
                "proof": {"file": rel if not rel.startswith("..") else hostcfg.portable(os.path.abspath(proof_path)),
                          "sha256": sha(proof_path), "verdict": proof["verdict"], "utc": proof.get("utc"),
                          "files_compared": row.get("files_compared"), "bytes_compared": row.get("bytes_compared"),
                          "earlier_producer": reproduced_from}}
            if reproduced_from["proof"]["earlier_producer"] is None:
                del reproduced_from["proof"]["earlier_producer"]
    m.update(measured)
    host = {k: run["host"].get(k) for k in ("node", "cpu", "libc") if run["host"].get(k)}
    m["reference"] = {
        "variant": "serial", "exe_sha256": run["exe_sha256"], "compiler": run.get("fingerprint", {}).get("compiler"),
        "wall_s": run["wall_s"],
        "label": "[M] single run, nice 19, taskset " + run["host"]["cpus"] + ", shared host (not a benchmark timing)",
        "utc": run["utc"], "host": host,
        "outputs": outputs,
    }
    if reproduced_from:
        m["reference"]["reproduced_from"] = reproduced_from
    save_manifest(case, m)
    print(f"[caseman] {case}: reference producer recorded from {rundir} ({len(outputs)} output hashes"
          f"{', unchanged' if old.get('outputs') else ''})")


def scratch_mib(case):
    """Estimate of the scratch one case holds at once in the gate (scripts/gate_m0_oracle.sh), in MiB - for the
    gate's scheduling only; the real peak is measured and reported in gate.json.  The largest moment is the end of
    the twin runs: the parity savepoint file (state after every iteration + after every sweep of iterations 1:2), the
    state of three twins after every iteration and the unformatted hotfile of eleven runs, each one AC2 in size.
    refrac also holds the run of the deliberate mutant (a second savepoint file and hotfile).
    Measured on dev-host (gate 3fe53b0) the cases held 1.16 .. 1.25 times the plain sum; 1.3 is used."""
    m = manifest(case)
    g = m["grid"]
    ac2 = (g.get("mcgrd") or g.get("nverts")) * g["mdc"] * g["msc"] * 4
    it = m["iterations"]
    n = (it + 4 * min(it, 2)) + 3 * it + 11
    if case == "refrac":
        n += (it + 4 * min(it, 2)) + 1
    return int(1.3 * ac2 * n / 2 ** 20) + 1


def freeze(case):
    m = manifest(case)
    for ent in m["inputs"]:
        d = ent.get("derived_from")
        if not d:
            continue
        rd = os.path.join(run_root(), f"{d['case']}-{d['variant']}")
        run = json.load(open(os.path.join(rd, "run.json")))
        if run["status"] != "ok" or run["variant"] != "serial":
            sys.exit("[caseman] producing run is not an ok serial run")
        src = os.path.join(rd, d["file"])
        dst = src_path(ent)
        if os.path.exists(dst) and sha(dst) != sha(src):
            sys.exit(f"[caseman] {dst} already frozen with a different hash; refusing to overwrite")
        shutil.copyfile(src, dst)
        prov = {"case": d["case"], "variant": d["variant"], "exe_sha256": run["exe_sha256"],
                "deck_sha256": run["deck_sha256"], "utc": run["utc"]}
        with open(dst + ".provenance.json", "w") as f:
            json.dump(prov, f, indent=1)
        ent["sha256"] = sha(dst)
        ent["provenance"] = prov
        print(f"[caseman] froze {ent['name']} sha256={ent['sha256'][:16]}… from {rd}")
    save_manifest(case, m)


def main():
    a = sys.argv[1:]
    if not a:
        sys.exit(__doc__)
    if a[0] == "list":
        print("\n".join(cases()))
    elif a[0] == "stage":
        stage(a[1], a[2])
    elif a[0] == "record":
        sys.exit(record(a[1], a[2], a[3], a[4], a[5]))
    elif a[0] == "adopt":
        adopt(a[1], a[2], a[a.index("--reproduced-from") + 1] if "--reproduced-from" in a else None)
    elif a[0] == "scratch":
        for c in a[1:] or cases():
            print(c, scratch_mib(c))
    elif a[0] == "freeze":
        freeze(a[1])
    elif a[0] == "get":
        print(manifest(a[1])[a[2]])
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
