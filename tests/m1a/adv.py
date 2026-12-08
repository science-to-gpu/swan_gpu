#!/usr/bin/env python3
"""Adversarial deck variants of lane m1a-transport (critic review 2026-12-05): a suite deck with a
few exact line edits, run with any SWAN executable. The gate runs every variant with the serial
oracle and with swangpu and compares all files (tests/m1a/cmp_run.py) plus the dispatch witness.

  adv.py list
  adv.py run <variant> <exe> <outdir>     outdir under $SWG_DATA or /tmp/swg_* (re-created)
Host settings ($SWG_DATA, $SWG_CPUS, python3 of the toolchain) come from scripts/host.sh: source it first (the gate
does). Environment is passed through to the executable. Exit 1 when SWAN did not end normally.
"""
import os, subprocess, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PY = os.environ.get("SWG_PY", "python3")


def host(var):
    v = os.environ.get(var, "")
    if not v:
        sys.exit("adv.py: %s is not set — source scripts/host.sh first" % var)
    return v

# variant: (base deck, [(exact line, replacement lines)], dispatch backends wanted with the lane switch,
#           refusal reason fragment or None, what it pins)
ADV = {
    # saved state across solves: MODGAM (swmod1.ftn:2726) is cleared by SWCOMP (swancom1.ftn:2347) and
    # read by the BKD breaker index (swancom1.ftn:5953) of a LATER Fortran solve
    "chain_modgam": ("m1a_harin_bsbt", [("COMPUTE", ["COMPUTE", "HOTFILE 'step1.hot' UNFORMATTED", "BREAKING BKD", "COMPUTE"])],
                     ["cuda", "fortran"], "ISURF", "device solve, then a Fortran solve that reads MODGAM"),
    # IBIPH = 3 with ITRIAD = 0: SWCOMP calls SWBIPM independently of ITRIAD (swancom1.ftn:1681)
    "biph3": ("m1a_refrac", [("OFF QUAD", ["TRIAD DCTA BIPH WIT 1.0", "OFF SOURCES", "OFF QUAD"])],
              ["fortran"], "IBIPH", "biphase model 3 without triads is refused"),
    # ITRACE > 0: STRACE prints the first entries of every solver routine and counts them in saved IENTs
    "trace": ("m1a_refrac", [("TEST 1,0", ["TEST 1,3"])], ["fortran"], "ITRACE", "subroutine trace is refused"),
    # another spectral resolution than the lockstep decks (MDC 8, MSC 16): final state bytes through the device
    "coarse": ("m1a_harin_bsbt", [("CGRID 6960.2 0. 0. 14789.8 22000. 98 88 CIRCLE 36 0.0521 1. 31",
                                   ["CGRID 6960.2 0. 0. 14789.8 22000. 98 88 CIRCLE 8 0.0521 1. 15"])],
               ["cuda"], None, "MDC = 8, MSC = 16"),
}


def main():
    if len(sys.argv) == 2 and sys.argv[1] == "list":
        for k, v in ADV.items():
            print(k, v[0], ",".join(v[2]), v[3] or "-", v[4], sep="\t")
        return 0
    if len(sys.argv) != 5 or sys.argv[1] != "run" or sys.argv[2] not in ADV:
        sys.stderr.write(__doc__)
        return 2
    name, exe, out = sys.argv[2], os.path.realpath(sys.argv[3]), os.path.abspath(sys.argv[4])
    base, edits = ADV[name][0], ADV[name][1]
    data = os.path.join(host("SWG_DATA"), "")
    if not (out.startswith(data) or out.startswith("/tmp/swg_")):
        sys.stderr.write("outdir must be under %s or /tmp/swg_*\n" % data)
        return 2
    if os.path.isdir(out):
        for n in os.listdir(out):
            os.unlink(os.path.join(out, n))   # files only; a sub-directory makes this fail on purpose
        os.rmdir(out)
    cm = os.path.join(ROOT, "oracle", "tools", "caseman.py")
    subprocess.run([PY, cm, "stage", base, out], check=True)
    deck = os.path.join(out, "INPUT")
    lines = open(deck).read().split("\n")
    for old, new in edits:
        hits = [i for i, l in enumerate(lines) if l.rstrip() == old]
        assert len(hits) == 1, (name, old, hits)
        lines[hits[0]:hits[0] + 1] = new
    open(deck, "w").write("\n".join(lines))
    tmo = subprocess.run([PY, cm, "get", base, "timeout_s"], check=True, stdout=subprocess.PIPE).stdout.decode().strip()
    cmd = "ulimit -c 0; exec nice -n 19 taskset -c %s timeout %s '%s' > console.log 2> stderr.txt" % (
        host("SWG_CPUS"), os.environ.get("SWG_TIMEOUT", tmo), exe)
    rc = subprocess.run(["bash", "-c", cmd], cwd=out).returncode
    if rc != 0 or not os.path.isfile(os.path.join(out, "norm_end")):
        sys.stderr.write("%s: abnormal end (rc=%d)\n" % (name, rc))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
