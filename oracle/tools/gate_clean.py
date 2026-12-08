#!/usr/bin/env python3
"""Remove the regenerable bulk of ONE gate run directory (called by scripts/gate_m0_oracle.sh).

    gate_clean.py <gate run dir> --case <case> [--dry-run]    after the checks of one case (the gate runs case by
                                                              case: generate -> check -> delete)
    gate_clean.py <gate run dir> --case <case> --fresh        before a case is generated: its run directories go
                                                              completely (a kept run.json would be taken for an
                                                              existing run) and so do its result files of an
                                                              earlier attempt in the same gate directory
    gate_clean.py <gate run dir> [--dry-run]                  everything that is left, after the verdict

--case removes, for that case only: the CONTENT of its run directories except run.json and determinism.json
          (runs/<case>-serial, runs/parity-*/<case>-*, runs/twin/<case>-*, runs/canary/<case>-*,
          runs/audit/<case>-audit), audit/<case>/ (per-sweep exchange files, native logs), creader/work-<case>/.
Without --case: runs/, audit/<case>/ of every case, creader/work*/.
Kept:     gate.json, steps.tsv, cases/, logs/, parity/, visit/, creader/*.json, twin/ (reports, proposals),
          audit/*.conflicts.json, audit/*.report.txt, excmask/, swgcmp_selftest.json.

Guards (exit 2, nothing removed): the directory must carry the marker `.swg_gate_dir` written by the gate script
and naming this very real path, must not be reached through a symlink (and, without --case, must hold a
gate.json); every target must be a real directory inside it.  Symlinks inside the removed trees are unlinked,
never followed.
"""
import json, os, shutil, sys

MARK = ".swg_gate_dir"
KEEP_IN_RUN_DIR = ("run.json", "determinism.json")


def refuse(msg):
    print("[gate-clean] REFUSED: " + msg, file=sys.stderr)
    sys.exit(2)


def tree_bytes(path):
    n = 0
    for d, _, files in os.walk(path):
        for f in files:
            try:
                n += os.lstat(os.path.join(d, f)).st_size
            except OSError:
                pass
    return n


def case_run_dirs(real, case):
    """Run directories of one case below runs/ (exact names <case>-<variant or mode>)."""
    out, runs = [], os.path.join(real, "runs")
    groups = [runs, os.path.join(runs, "twin"), os.path.join(runs, "canary"), os.path.join(runs, "audit")]
    if os.path.isdir(runs):
        groups += [os.path.join(runs, n) for n in sorted(os.listdir(runs)) if n.startswith("parity-")]
    for g in groups:
        if os.path.isdir(g) and not os.path.islink(g):
            out += [os.path.join(g, n) for n in sorted(os.listdir(g))
                    if n.startswith(case + "-") and os.path.isdir(os.path.join(g, n))]
    return out


def main(argv):
    argv = list(argv)
    case = None
    if "--case" in argv:
        i = argv.index("--case")
        if i + 1 >= len(argv) or not argv[i + 1].replace("_", "").isalnum():
            refuse("--case needs a case name")
        case = argv[i + 1]
        del argv[i:i + 2]
    args = [a for a in argv if not a.startswith("--")]
    dry, fresh = "--dry-run" in argv, "--fresh" in argv
    if len(args) != 1 or any(a not in ("--dry-run", "--fresh") for a in argv if a.startswith("--")) or (fresh and not case):
        refuse("usage: gate_clean.py <gate run dir> [--case <case> [--fresh]] [--dry-run]")
    g = os.path.abspath(args[0])
    real = os.path.realpath(g)
    if g != real or os.path.islink(args[0].rstrip("/")):
        refuse("%s is reached through a symlink (real path %s)" % (args[0], real))
    if len([p for p in real.split(os.sep) if p]) < 4:
        refuse("%s is too close to the file system root" % real)
    mark = os.path.join(real, MARK)
    if not os.path.isfile(mark) or open(mark).read().strip() != real:
        refuse("%s has no marker %s naming it: not a directory created by scripts/gate_m0_oracle.sh" % (real, MARK))
    if case is None and not os.path.isfile(os.path.join(real, "gate.json")):
        refuse("%s has no gate.json" % real)
    audit, creader = os.path.join(real, "audit"), os.path.join(real, "creader")
    emptied = []                                   # run directories of one case: content goes, run.json stays
    if case is None:
        targets = [os.path.join(real, "runs")]
        if os.path.isdir(audit) and not os.path.islink(audit):
            targets += [os.path.join(audit, n) for n in sorted(os.listdir(audit)) if os.path.isdir(os.path.join(audit, n))]
        if os.path.isdir(creader) and not os.path.islink(creader):
            targets += [os.path.join(creader, n) for n in sorted(os.listdir(creader))
                        if n.startswith("work") and os.path.isdir(os.path.join(creader, n))]
    else:
        targets = [os.path.join(audit, case), os.path.join(creader, "work-" + case)]
        emptied = case_run_dirs(real, case)
    stale = []                                     # result files of an earlier attempt (exact names, --fresh only)
    if fresh:
        targets, emptied = targets + emptied, []
        stale = [os.path.join(real, *rel) for rel in (
            ("parity", case + ".json"), ("excmask", case + ".json"), ("visit", case + ".json"), ("creader", case + ".json"),
            ("twin", "parts", case + ".json"), ("audit", case + ".conflicts.json"), ("audit", case + ".report.txt"),
            ("parity", "mutant", case + ".json"), ("cleaned", case + ".json"))]
        if case == "haringvliet01":
            stale.append(os.path.join(real, "parity", "mutant", "negatives.json"))
    removed, total = [], 0
    for t in targets + emptied:
        if not os.path.lexists(t):
            continue
        if os.path.islink(t) or not os.path.isdir(t) or not os.path.realpath(t).startswith(real + os.sep):
            refuse("target %s is not a real directory inside %s" % (t, real))
    for t in targets:
        if not os.path.lexists(t):
            continue
        b = tree_bytes(t)
        if not dry:
            shutil.rmtree(t)
        removed.append({"path": os.path.relpath(t, real), "bytes": b})
        total += b
    for d in emptied:
        b = 0
        for n in sorted(os.listdir(d)):
            if n in KEEP_IN_RUN_DIR:
                continue
            p = os.path.join(d, n)
            if os.path.islink(p) or not os.path.isdir(p):
                b += os.lstat(p).st_size
                if not dry:
                    os.unlink(p)
            else:
                b += tree_bytes(p)
                if not dry:
                    shutil.rmtree(p)
        removed.append({"path": os.path.relpath(d, real) + "/* (run.json kept)", "bytes": b})
        total += b
    for f in stale:
        if os.path.isfile(f) and not os.path.islink(f):
            b = os.lstat(f).st_size
            if not dry:
                os.unlink(f)
            removed.append({"path": os.path.relpath(f, real), "bytes": b})
            total += b
    rec = {"gate_dir": real, "case": case, "fresh": fresh, "dry_run": dry, "removed": removed, "bytes": total}
    if not dry and removed and not fresh:
        os.makedirs(os.path.join(real, "cleaned"), exist_ok=True)
        with open(os.path.join(real, "cleaned", (case or "final") + ".json"), "w") as f:
            json.dump(rec, f, indent=1)
    print("[gate-clean] %s%s %.2f GB in %d entries under %s (%s)"
          % ("case %s: " % case if case else "", "would remove" if dry else "removed", total / 1e9, len(removed), real,
             "fresh start of the case" if fresh else "kept: gate.json, logs, proof JSONs, reports"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
