#!/usr/bin/env python3
"""Cross-host proof of the serial oracle: the outputs of the suite on THIS host against the outputs of another host.

  crosshost.py --old <dir> --new <dir> --out <json> [case ...]      (default: all suite cases)

<dir> holds one run directory <case>-serial per case (scripts/run_case.sh: run.json + every output file).
Every output file is compared BYTE FOR BYTE, the unformatted hotfile included.  The only tolerated difference is the
PRINT rule of ledger L0012: the one line "Execution started at …" is dropped (asserted to occur exactly once on each
side; lines prefixed ' SWG: ' must not occur in a serial run).  Nothing else is masked and no number is interpreted:
a difference is reported with file, first differing offset and the count of differing bytes, never adapted.

Per case the proof also demands: both runs status ok with the same iteration count (= the case manifest), the same
set of output files, every file on disk equal to the hash its run.json recorded (the archive is intact), and the old
side equal to the hashes of the case manifest (the old side IS the committed reference).

Verdict IDENTICAL only if every file of every case is equal.  --selftest proves on a real pair that the comparison
can fail: one flipped bit, a truncated file, a missing file, a changed PRINT line and a second time-stamp line must
each be reported; exit 0 only if they all are.
"""
import argparse, json, os, shutil, sys, tempfile, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import caseman  # noqa: E402

STAMP = b"Execution started at"
SWGNOTE = b" SWG: "
CHUNK = 1 << 22


def first_diff(a, b):
    """(equal, first differing offset, number of differing bytes over the common length, size a, size b) of two files."""
    sa, sb = os.path.getsize(a), os.path.getsize(b)
    first, ndiff, off = None, 0, 0
    with open(a, "rb") as fa, open(b, "rb") as fb:
        while True:
            xa, xb = fa.read(CHUNK), fb.read(CHUNK)
            if not xa or not xb:
                break
            if xa != xb:
                n = min(len(xa), len(xb))
                for i in range(n):
                    if xa[i] != xb[i]:
                        ndiff += 1
                        if first is None:
                            first = off + i
            off += min(len(xa), len(xb))
    if sa != sb and first is None:
        first = min(sa, sb)
    return first is None and sa == sb, first, ndiff, sa, sb


def print_body(path):
    """PRINT without its time-stamp line; (bytes, number of time-stamp lines, number of ' SWG: ' lines)."""
    with open(path, "rb") as f:
        lines = f.read().split(b"\n")
    return (b"\n".join(l for l in lines if STAMP not in l), sum(STAMP in l for l in lines),
            sum(l.startswith(SWGNOTE) for l in lines))


def compare_file(name, a, b):
    if name == "PRINT":
        xa, na, ga = print_body(a)
        xb, nb, gb = print_body(b)
        res = {"rule": "L0012: line 'Execution started at' dropped (exactly once per side), no ' SWG: ' line",
               "stamp_lines": [na, nb], "swg_lines": [ga, gb], "bytes": [os.path.getsize(a), os.path.getsize(b)]}
        first = None
        if xa != xb:
            n = min(len(xa), len(xb))
            first = next((i for i in range(n) if xa[i] != xb[i]), n)
        res["first_differing_offset_after_masking"] = first
        res["equal"] = bool(xa == xb and na == 1 and nb == 1 and ga == 0 and gb == 0)
        return res
    eq, first, ndiff, sa, sb = first_diff(a, b)
    return {"equal": bool(eq), "bytes": [sa, sb], "first_differing_offset": first, "differing_bytes": ndiff}


def compare_case(case, old, new):
    od, nd = os.path.join(old, f"{case}-serial"), os.path.join(new, f"{case}-serial")
    out = {"case": case, "files": {}, "notes": []}
    try:
        ro, rn = json.load(open(os.path.join(od, "run.json"))), json.load(open(os.path.join(nd, "run.json")))
    except Exception as e:      # a missing run is a failure of the case, never a skip
        out.update(equal=False, notes=[f"run.json missing/unreadable: {e}"])
        return out
    m = caseman.manifest(case)
    out["old"] = {"exe_sha256": ro["exe_sha256"], "compiler": ro.get("fingerprint", {}).get("compiler"), "utc": ro["utc"],
                  "status": ro["status"], "iterations": ro["iterations"]}
    out["new"] = {"exe_sha256": rn["exe_sha256"], "compiler": rn.get("fingerprint", {}).get("compiler"), "utc": rn["utc"],
                  "status": rn["status"], "iterations": rn["iterations"], "wall_s": rn["wall_s"]}
    ok = True
    for side, r in (("old", ro), ("new", rn)):
        if not (r["status"] == "ok" and r["exit_code"] == 0 and r["iterations"] == m["iterations"] and r["variant"] == "serial"):
            out["notes"].append(f"{side} run: status/exit code/iterations/variant not as the manifest demands")
            ok = False
    fo, fn = set(ro["outputs"]), set(rn["outputs"])
    out["missing_on_new"], out["extra_on_new"] = sorted(fo - fn), sorted(fn - fo)
    ok &= fo == fn
    for f in sorted(fo & fn):
        a, b = os.path.join(od, f), os.path.join(nd, f)
        if not (os.path.isfile(a) and os.path.isfile(b)):
            out["files"][f] = {"equal": False, "note": "file not on disk"}
            ok = False
            continue
        res = compare_file(f, a, b)
        # the files on disk are the ones the runs recorded (archive intact, new run directory untouched)
        res["old_file_is_recorded_hash"] = caseman.sha(a) == ro["outputs"][f]["sha256"]
        res["new_file_is_recorded_hash"] = caseman.sha(b) == rn["outputs"][f]["sha256"]
        res["unformatted"] = f.endswith((".hot", ".mat"))
        ok &= res["equal"] and res["old_file_is_recorded_hash"] and res["new_file_is_recorded_hash"]
        out["files"][f] = res
    # the old side is the committed reference: its hashes are the manifest's
    ref = m["reference"]["outputs"]
    out["old_equals_manifest"] = bool(ref and all(ro["outputs"].get(f, {}).get("sha256") == h for f, h in ref.items())
                                      and ro["exe_sha256"] == m["reference"]["exe_sha256"])
    out["new_equals_manifest_hashes"] = bool(ref and all(rn["outputs"].get(f, {}).get("sha256") == h for f, h in ref.items()))
    out["bit_preserving_compared"] = sorted(f for f in m["bit_preserving_outputs"] if out["files"].get(f, {}).get("equal") is not None)
    ok &= out["old_equals_manifest"] and set(m["bit_preserving_outputs"]) <= set(out["files"])
    out["files_compared"] = len(out["files"])
    out["files_equal"] = sum(1 for v in out["files"].values() if v["equal"])
    out["bytes_compared"] = sum(min(v["bytes"]) for v in out["files"].values() if "bytes" in v)
    out["equal"] = bool(ok and out["files_compared"] > 0 and out["files_equal"] == out["files_compared"])
    return out


def selftest(old, new, case):
    """The comparison must be able to fail: mutate a copy of the new run directory in five ways."""
    src = os.path.join(new, f"{case}-serial")
    checks = []
    with tempfile.TemporaryDirectory(prefix="swg_crosshost_selftest_") as tmp:
        def fresh(tag):
            root = os.path.join(tmp, tag)
            shutil.copytree(src, os.path.join(root, f"{case}-serial"))
            return root, os.path.join(root, f"{case}-serial")

        def rehash(d, f):       # the mutant must be caught by the byte comparison itself, not by the hash bookkeeping
            rj = os.path.join(d, "run.json")
            r = json.load(open(rj))
            r["outputs"][f] = {"sha256": caseman.sha(os.path.join(d, f)), "bytes": os.path.getsize(os.path.join(d, f))}
            json.dump(r, open(rj, "w"))

        base = compare_case(case, old, new)
        checks.append({"check": "unmodified pair is equal", "ok": base["equal"]})
        hot = caseman.manifest(case)["bit_preserving_outputs"][0]
        off = os.path.getsize(os.path.join(src, hot)) // 2 + 3
        root, d = fresh("bit")
        with open(os.path.join(d, hot), "r+b") as f:
            f.seek(off)
            b = f.read(1)
            f.seek(off)
            f.write(bytes([b[0] ^ 1]))
        rehash(d, hot)
        r = compare_case(case, old, root)
        checks.append({"check": f"one flipped bit in {hot} at offset {off} is reported at that offset",
                       "ok": (not r["equal"]) and r["files"][hot]["first_differing_offset"] == off
                             and r["files"][hot]["differing_bytes"] == 1 and r["files_equal"] == r["files_compared"] - 1})
        root, d = fresh("trunc")
        n = os.path.getsize(os.path.join(d, hot))
        with open(os.path.join(d, hot), "r+b") as f:
            f.truncate(n - 4)
        rehash(d, hot)
        r = compare_case(case, old, root)
        checks.append({"check": f"{hot} shorter by 4 bytes is reported at the end of the short file",
                       "ok": (not r["equal"]) and r["files"][hot]["first_differing_offset"] == n - 4})
        root, d = fresh("missing")
        rj = os.path.join(d, "run.json")
        rr = json.load(open(rj))
        del rr["outputs"][hot]
        json.dump(rr, open(rj, "w"))
        r = compare_case(case, old, root)
        checks.append({"check": f"{hot} missing on the new side is reported", "ok": (not r["equal"]) and r["missing_on_new"] == [hot]})
        root, d = fresh("print")
        p = os.path.join(d, "PRINT")
        lines = open(p, "rb").read().split(b"\n")
        i = max(k for k, l in enumerate(lines) if l.strip() and STAMP not in l)
        lines[i] = lines[i] + b" "
        open(p, "wb").write(b"\n".join(lines))
        rehash(d, "PRINT")
        r = compare_case(case, old, root)
        checks.append({"check": "one added blank in a PRINT line that is not the time stamp is reported",
                       "ok": (not r["equal"]) and r["files"]["PRINT"]["first_differing_offset_after_masking"] is not None})
        root, d = fresh("stamp")
        p = os.path.join(d, "PRINT")
        x = open(p, "rb").read()
        open(p, "wb").write(x + b" " + STAMP + b" a second time\n")
        rehash(d, "PRINT")
        r = compare_case(case, old, root)
        checks.append({"check": "a second 'Execution started at' line is not masked away",
                       "ok": (not r["equal"]) and r["files"]["PRINT"]["stamp_lines"][1] == 2})
    return checks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--old-label", default="old host")
    ap.add_argument("--new-label", default="this host")
    ap.add_argument("--archive-sha256", default=None)
    ap.add_argument("--selftest", default=None, metavar="CASE", help="also run the negative self-test on this case")
    ap.add_argument("cases", nargs="*")
    a = ap.parse_args()
    cases = a.cases or caseman.cases()
    rows = {c: compare_case(c, a.old, a.new) for c in cases}
    diffs = [{"case": c, "file": f, **{k: v for k, v in r.items() if k != "equal"}}
             for c, row in rows.items() for f, r in row["files"].items() if not r["equal"]]
    st = selftest(a.old, a.new, a.selftest) if a.selftest else None
    ident = all(r["equal"] for r in rows.values()) and len(rows) == len(caseman.cases())
    out = {"what": "serial oracle outputs, host against host, byte for byte (PRINT: rule L0012)",
           "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "old": a.old_label, "new": a.new_label,
           "old_dir": os.path.abspath(a.old), "new_dir": os.path.abspath(a.new), "archive_sha256": a.archive_sha256,
           "old_exe_sha256": sorted({r.get("old", {}).get("exe_sha256") for r in rows.values()} - {None}),
           "new_exe_sha256": sorted({r.get("new", {}).get("exe_sha256") for r in rows.values()} - {None}),
           "cases": len(rows), "cases_identical": sum(r["equal"] for r in rows.values()),
           "files_compared": sum(r.get("files_compared", 0) for r in rows.values()),
           "files_equal": sum(r.get("files_equal", 0) for r in rows.values()),
           "bytes_compared": sum(r.get("bytes_compared", 0) for r in rows.values()),
           "unformatted_files_compared": sum(1 for r in rows.values() for v in r["files"].values() if v.get("unformatted")),
           "differences": diffs, "selftest": st,
           "selftest_pass": None if st is None else all(c["ok"] for c in st),
           "verdict": "IDENTICAL" if ident else ("DIFFERENT" if diffs or not all(r["equal"] for r in rows.values())
                                                 else "INCOMPLETE (not the whole suite)"), "per_case": rows}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    for c, r in rows.items():
        print(f"[crosshost] {c}: {'identical' if r['equal'] else 'DIFFERENT'}  files {r.get('files_equal')}/{r.get('files_compared')} "
              f"bytes {r.get('bytes_compared')}  {'; '.join(r['notes'])}")
    for d in diffs:
        print(f"[crosshost] DIFFERENCE {d['case']} {d['file']}: {json.dumps({k: v for k, v in d.items() if k not in ('case', 'file')})}")
    if st is not None:
        for c in st:
            print(f"[crosshost] selftest {'ok  ' if c['ok'] else 'FAIL'} {c['check']}")
    print(f"[crosshost] {out['verdict']}: {out['cases_identical']}/{out['cases']} cases, {out['files_equal']}/{out['files_compared']} files, "
          f"{out['bytes_compared']} bytes -> {a.out}")
    return 0 if ident and (st is None or out["selftest_pass"]) else 1


if __name__ == "__main__":
    sys.exit(main())
