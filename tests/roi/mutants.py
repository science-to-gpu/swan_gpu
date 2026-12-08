#!/usr/bin/env python3
"""Deletion-sensitivity of the ROI oracle comparison (lane m2-roi-extract).

  mutants.py <fixture_root> <workdir> <out.json>

Every mutant is one exact string replacement in a COPY of src/roi (the production tree is never touched).  The copy
is compiled with the cpu backend into a private roi_oracle (tests/roi/roi_oracle.cpp) and run against the oracle
fixtures (tests/roi/mkfixture.py bundles under <fixture_root>), and into a private roi_unit (cpu-only, reduced
sizes).  A mutant is KILLED when roi_oracle reports mismatches against SWAN's serial output (exit 1) on at least one
fixture or roi_unit fails; the per-fixture record says which.  The unmutated copy (control) must PASS
on every fixture, else the run is void.  Mutating the single-source header roi_extract.h changes cpu and cuda alike;
the cuda == cpu identity is proven separately (C1/C2).
"""
import json, os, re, shutil, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
H = "src/roi/roi_extract.h"

MUTANTS = [
    ("nautical_sign_flip", H, "bx::sub_f(bx::add_f(180.0f, dnorth), degree)", "bx::add_f(bx::add_f(180.0f, dnorth), degree)",
     "DEGCNV 180 + DNORTH + DEGREE"),
    ("inrhog_rhog_omitted", H, "f1 = bx::mul_f(bx::mul_f(f1, c.rho), c.grav);", "f1 = bx::mul_f(f1, 1.0f);",
     "DISSURF in m2/s although INRHOG = 1"),
    ("tps_lastbin_ovexcv_omitted", H, "o.tps = c.ovexcv[SWG_ROI_TPS];                          // ISIGM = MSC",
     "o.tps = (isigm == msc) ? bx::div_f(bx::mul_f(2.0f, c.pi), sig[msc - 1]) : c.ovexcv[SWG_ROI_TPS];  // ISIGM = MSC",
     "TPS = 2 pi / SPCSIG(MSC) at the last bin instead of OVEXCV"),
    ("ubot_urms_swap", H, "return bx::mul_f(bx::sqrt_f(2.0f), ub);", "return ub;", "UBOT delivers URMS (no SQRT(2.))"),
    ("dir_calm_zero", H, "  } else {\n    o.dir = c.ovexcv[SWG_ROI_DIR];", "  } else {\n    o.dir = 0.0f;", "calm DIR 0 instead of OVEXCV"),
    ("dir_wrap_period", H, "dirdeg = bx::add_f(dirdeg, 360.0f);", "dirdeg = bx::add_f(dirdeg, 180.0f);",
     "negative DIRDEG wrapped by 180"),
    ("dir_wrap_removed", H, "if (dirdeg < 0.0f) {", "if (dirdeg < -1000.0f) {",
     "explicit wrap removed (nautical DIRDEG in (-180,-90) rounds differently; no fixture node there: killed by U3)"),
    ("tps_fit_sign", H, "if (aa < 0.0f) {", "if (aa > 0.0f) {", "parabola branch A.LT.0 inverted"),
    ("hs_no_tail", H, "o.hs = (s.etot_hs >= 0.0f) ? bx::mul_f(4.0f, bx::sqrt_f(s.etot_hs)) : 0.0f;",
     "o.hs = (s.etot_hs >= 0.0f) ? bx::mul_f(4.0f, bx::sqrt_f(bx::mul_f(s.etot_hs, 0.999f))) : 0.0f;",
     "HS energy scaled by 0.999 (lost tail)"),
    ("swipol_depmin_strict", H, "if (dep2[n.k[0] - 1] <= depmin) return excval;", "if (dep2[n.k[0] - 1] < depmin) return excval;",
     "DEP2 == DEPMIN counted wet (needs a node with DEP2 exactly DEPMIN: may survive)"),
]
FIXTURES = ["surfspot_a", "surfspot_a_inrhog", "surfspot_b_naut", "wcap_calm"]


def compile_copy(src_roi, workdir, name):
    exe = os.path.join(workdir, name, "roi_oracle")
    cxx = os.environ.get("CXX", "g++")
    cmd = [cxx, "-O2", "-std=c++17", "-ffp-contract=off", "-fno-fast-math", "-Wall", "-Werror",
           f"-I{os.path.dirname(src_roi)}", f"-I{os.path.join(ROOT, 'src')}", f'-DSWG_BUILD_ID="mutant-{name}"',
           os.path.join(ROOT, "tests/roi/roi_oracle.cpp"), os.path.join(src_roi, "roi_cpu.cpp"),
           os.path.join(src_roi, "roi_nocuda.cpp"), "-o", exe]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"[mutants] compile of {name} failed:\n{r.stderr[-3000:]}")
    return exe


def compile_unit(src_roi, workdir, name):
    exe = os.path.join(workdir, name, "roi_unit")
    cxx = os.environ.get("CXX", "g++")
    cmd = [cxx, "-O2", "-std=c++17", "-ffp-contract=off", "-fno-fast-math", "-Wall", "-Werror",
           f"-I{os.path.dirname(src_roi)}", f"-I{os.path.join(ROOT, 'src')}", f'-DSWG_BUILD_ID="mutant-{name}"',
           os.path.join(ROOT, "tests/roi/roi_unit.cpp"), os.path.join(src_roi, "roi_cpu.cpp"),
           os.path.join(src_roi, "roi_nocuda.cpp"), "-o", exe]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"[mutants] compile of roi_unit {name} failed:\n{r.stderr[-3000:]}")
    return exe


def run_unit(exe):
    r = subprocess.run([exe, "--cpu-only", "--atan2-n", "200000", "--rounds", "20"], capture_output=True, text=True)
    if r.returncode not in (0, 1):
        return "error", r.stdout[-500:] + r.stderr[-500:]
    failed = [m.group(1) for m in re.finditer(r"\[roi_unit\] (\S+)\s+checked\s+\d+\s+failed\s+(\d+)", r.stdout)
              if m.group(2) != "0"]
    return ("pass" if r.returncode == 0 else "fail"), failed


def run(exe, fixture_root, fx, workdir, name):
    out = os.path.join(workdir, name, f"{fx}.json")
    r = subprocess.run([exe, os.path.join(fixture_root, fx), out], capture_output=True, text=True)
    if r.returncode not in (0, 1):
        return "error", r.stderr[-500:]
    d = json.load(open(out))
    return ("pass" if r.returncode == 0 else "fail"), {k: v for k, v in d["O1_per_quantity"].items() if v["mismatched"]}


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    fixture_root, workdir, outp = (os.path.abspath(a) for a in sys.argv[1:])
    if os.path.exists(workdir):
        sys.exit(f"[mutants] {workdir} exists")
    os.makedirs(workdir)
    fxs = [f for f in FIXTURES if os.path.exists(os.path.join(fixture_root, f, "meta.txt"))]
    if fxs != FIXTURES:
        sys.exit(f"[mutants] fixtures missing: {sorted(set(FIXTURES) - set(fxs))}")
    res = {"format": "swg-roi-mutants-1", "fixtures": FIXTURES, "mutants": {}}
    for name, path, old, new, what in [("control", None, None, None, "unmutated copy")] + MUTANTS:
        d = os.path.join(workdir, name)
        shutil.copytree(os.path.join(ROOT, "src", "roi"), os.path.join(d, "src", "roi"))
        if path is not None:
            f = os.path.join(d, path)
            s = open(f).read()
            if s.count(old) != 1:
                sys.exit(f"[mutants] {name}: pattern found {s.count(old)} times (must be exactly once)")
            open(f, "w").write(s.replace(old, new))
        exe = compile_copy(os.path.join(d, "src", "roi"), workdir, name)
        per = {}
        for fx in FIXTURES:
            st, info = run(exe, fixture_root, fx, workdir, name)
            per[fx] = {"status": st, "mismatched_quantities": info}
        st, info = run_unit(compile_unit(os.path.join(d, "src", "roi"), workdir, name))
        per["roi_unit"] = {"status": st, "failed_tests": info}
        killed = any(v["status"] == "fail" for v in per.values())
        errors = [k for k, v in per.items() if v["status"] == "error"]
        res["mutants"][name] = {"what": what, "killed": killed, "errors": errors, "per_fixture": per}
        print(f"[mutants] {name:28s} {'KILLED' if killed else ('control PASS' if name == 'control' else 'survived')}"
              f"{' ERRORS ' + str(errors) if errors else ''}  "
              + " ".join(f"{k}:{v['status']}" for k, v in per.items()))
        shutil.rmtree(d)
    ctl = res["mutants"].pop("control")
    res["control_pass"] = not ctl["killed"] and not ctl["errors"]
    res["killed"] = sum(1 for m in res["mutants"].values() if m["killed"])
    res["survived"] = sorted(k for k, m in res["mutants"].items() if not m["killed"])
    res["required_killed"] = ["nautical_sign_flip", "inrhog_rhog_omitted", "tps_lastbin_ovexcv_omitted", "ubot_urms_swap",
                              "dir_calm_zero", "dir_wrap_period", "dir_wrap_removed", "tps_fit_sign", "hs_no_tail"]
    res["pass"] = res["control_pass"] and all(res["mutants"][k]["killed"] for k in res["required_killed"])
    json.dump(res, open(outp, "w"), indent=1)
    os.rmdir(workdir)
    print(f"[mutants] control {'PASS' if res['control_pass'] else 'FAIL'}, killed {res['killed']}/{len(MUTANTS)}, "
          f"survived {res['survived']} -> {'PASS' if res['pass'] else 'FAIL'}")
    sys.exit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
