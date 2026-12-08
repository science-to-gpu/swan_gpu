#!/usr/bin/env python3
"""Generate the suite manifests tests/cases/<case>/{INPUT.swn,case.json} from the pinned sources.

Official cases come from external/testcases (tarballs pinned in oracle/SHA256SUMS); the Canairy
decks are imported from one real time point of ~/src/canairy_waves run s6_surf_20260613 and their
large inputs are copied to $SWG_DATA/cases/<case>/ (scripts/host.sh; only deck + manifest live in git).  The
manifests name these files as "$SWG_DATA/cases/…" (resolved by oracle/tools/hostcfg.py), never by a host path.

The only change to a deck is the appended bit-preserving output request
    HOTFILE 'swg_final.hot' UNFORMATTED
(after COMPUTE, before STOP); it does not alter the computation.  Idempotent: measured fields
(effective_options, grid, iterations, reference) already present in a manifest are kept.

usage: mkcases.py [--canairy-src DIR]     DIR (or $SWG_CANAIRY_SRC) = canairy_waves run directory s6_surf_20260613;
                                          needed only when a Canairy input is not yet under $SWG_DATA/cases
"""
import hashlib, json, os, shutil, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hostcfg  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CASES_DATA = hostcfg.data("cases")
HOT = "swg_final.hot"
T = "external/testcases"

# case -> (deck source, [input files], title, kind, timeout_s)
OFFICIAL = {
    "refrac":        (f"{T}/refrac/refrac/a11refr.swn", ["a11refr.bot", "a11refr.loc"],
                      "refraction on a plane beach, sector, no sources", "structured", 300),
    "shoal01":       (f"{T}/shoal/shoal/a21sho01.swn", ["a21shoa.bot", "a21shoa.loc"],
                      "shoaling, sloping beach, regular grid", "structured", 300),
    "shoal02":       (f"{T}/shoal/shoal/a21sho02.swn", ["a21shoa.bot", "a21shoa.loc", "a21shoa.node", "a21shoa.ele"],
                      "shoaling, sloping beach, unstructured mesh", "unstructured", 300),
    "shoal03":       (f"{T}/shoal/shoal/a21sho03.swn", ["step.bot", "a21shoa.loc"],
                      "shoaling, stepwise profile, regular grid", "structured", 300),
    "shoal04":       (f"{T}/shoal/shoal/a21sho04.swn", ["step.bot", "a21shoa.loc", "a21shoa.node", "a21shoa.ele"],
                      "shoaling, stepwise profile, unstructured mesh", "unstructured", 300),
    "slancur":       (f"{T}/slancur/slancur/a33curs.swn", ["a33curs.bot", "a33curs.cur", "a33curs.loc"],
                      "slanting current, sector, whitecapping off", "structured", 600),
    "ring":          (f"{T}/ring/ring/ring.swn", ["ring.bot", "ring.cur", "ring.spc"],
                      "current ring, QC scattering (SCAT 2)", "structured", 3600),
    "haringvliet01": (f"{T}/haringvliet/haringvliet/f31har01.swn", ["f31hari.bot", "f31hari.loc", "f31har01.bnd"],
                      "Haringvliet 01 (P1 case): GEN3 Westhuysen, SORDUP, DCTA triads, DIA", "structured", 900),
    "haringvliet02": (f"{T}/haringvliet/haringvliet/f31har02.swn", ["f31hari.bot", "f31hari.loc", "f31har02.bnd"],
                      "Haringvliet 02", "structured", 900),
    "haringvliet03": (f"{T}/haringvliet/haringvliet/f31har03.swn", ["f31hari.bot", "f31hari.loc", "f31har03.bnd"],
                      "Haringvliet 03", "structured", 900),
    "haringvliet04": (f"{T}/haringvliet/haringvliet/f31har04.swn", ["f31hari.bot", "f31hari.loc", "f31har04.bnd"],
                      "Haringvliet 04", "structured", 900),
    "f32harin":      (f"{T}/f32harin/f32harin/f32har01.swn", ["f31hari.bot", "f31hari.loc", "f31har01.bnd", "f32hari.node", "f32hari.ele"],
                      "Haringvliet on an unstructured mesh (5,961 vertices)", "unstructured", 1800),
}

CANAIRY_TP = "20260320_06"
DERIVED = {f"nestbnd_{CANAIRY_TP}": {"case": "canairy_parent", "variant": "serial", "file": f"nestbnd_{CANAIRY_TP}"}}
CANAIRY = {
    "canairy_parent": (f"parent_{CANAIRY_TP}.swn", ["tenerife_island.bot", "wind_20260320_0600.dat"],
                       "Canairy parent 291x195, spherical CCM, BSBT, Westhuysen, wind field, NESTOUT; time point 2026-03-20T06",
                       "structured", 3600),
    "canairy_nest":   (f"nest_{CANAIRY_TP}.swn", ["nest.bot", "wind_20260320_0600.dat", f"nestbnd_{CANAIRY_TP}"],
                       "Canairy nest 315x246 (50 m), BOUNDNEST1 from the parent; time point 2026-03-20T06",
                       "structured", 3600),
}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def add_hotfile(text):
    """Insert the HOTFILE request after the last COMPUTE line (before STOP)."""
    lines = text.splitlines()
    idx = max(i for i, l in enumerate(lines) if l.strip().upper().startswith("COMP"))
    lines.insert(idx + 1, f"HOTFILE '{HOT}' UNFORMATTED")
    return "\n".join(lines) + "\n"


def write_case(case, deck_src_abs, deck_src_label, inputs, title, kind, timeout, source):
    d = os.path.join(ROOT, "tests", "cases", case)
    os.makedirs(d, exist_ok=True)
    with open(deck_src_abs, "r", errors="replace") as f:
        orig = f.read()
    with open(os.path.join(d, "INPUT.swn"), "w") as f:
        f.write(add_hotfile(orig))
    mpath = os.path.join(d, "case.json")
    old = json.load(open(mpath)) if os.path.exists(mpath) else {}
    m = {
        "case": case,
        "title": title,
        "kind": kind,
        "source": source,
        "deck": "INPUT.swn",
        "deck_sha256": sha(os.path.join(d, "INPUT.swn")),
        "deck_origin": {"path": deck_src_label, "sha256": sha(deck_src_abs),
                        "changes": [f"appended: HOTFILE '{HOT}' UNFORMATTED (bit-preserving output, no effect on the solve)"]},
        "inputs": inputs,
        "bit_preserving_outputs": [HOT],
        "volatile_outputs": ["PRINT", "swaninit", "norm_end", "Errfile"],
        "timeout_s": timeout,
    }
    for k in ("grid", "effective_options", "iterations", "reference", "notes", "savepoints"):
        if k in old:
            m[k] = old[k]
    with open(mpath, "w") as f:
        json.dump(m, f, indent=1, sort_keys=False)
        f.write("\n")


def need_src(can_src, missing):
    if not can_src or not os.path.isdir(can_src):
        sys.exit(f"[mkcases] {missing} is missing and no Canairy source directory is given (--canairy-src / SWG_CANAIRY_SRC)")
    return can_src


def main():
    can_src = os.environ.get("SWG_CANAIRY_SRC")
    if "--canairy-src" in sys.argv:
        can_src = sys.argv[sys.argv.index("--canairy-src") + 1]
    for case, (deck, files, title, kind, tmo) in OFFICIAL.items():
        base = os.path.dirname(deck)
        inputs = [{"name": f, "src": f"{base}/{f}", "sha256": sha(os.path.join(ROOT, base, f))} for f in files]
        tar = base.split("/")[2] + ".tar.gz"
        write_case(case, os.path.join(ROOT, deck), deck, inputs, title, kind, tmo,
                   f"official SWAN test case, {tar} (pinned in oracle/SHA256SUMS)")
    for case, (deck, files, title, kind, tmo) in CANAIRY.items():
        dst = os.path.join(CASES_DATA, case)
        os.makedirs(dst, exist_ok=True)
        inputs = []
        for f in files:
            p = os.path.join(dst, f)
            if f in DERIVED:
                # never taken from the operational (MPI, block-Jacobi) run: produced by the serial
                # oracle run of the parent case and frozen by `caseman.py freeze <case>`
                ent = {"name": f, "src": hostcfg.portable(p), "sha256": sha(p) if os.path.exists(p) else None,
                       "derived_from": DERIVED[f]}
                if os.path.exists(p + ".provenance.json"):
                    ent["provenance"] = json.load(open(p + ".provenance.json"))
                inputs.append(ent)
                continue
            if not os.path.exists(p):
                shutil.copyfile(os.path.join(need_src(can_src, p), f), p)
            inputs.append({"name": f, "src": hostcfg.portable(p), "sha256": sha(p)})
        dp = os.path.join(dst, deck)
        if not os.path.exists(dp):
            shutil.copyfile(os.path.join(need_src(can_src, dp), deck), dp)
        write_case(case, dp, hostcfg.portable(dp), inputs, title, kind, tmo,
                   "canairy_waves run s6_surf_20260613 (SWAN 41.51 operational decks), time point 2026-03-20T06")
    print("suite manifests written:", ", ".join(list(OFFICIAL) + list(CANAIRY)))


if __name__ == "__main__":
    main()
