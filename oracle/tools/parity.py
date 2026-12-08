#!/usr/bin/env python3
"""Parity proof: an instrumented oracle variant must reproduce the serial oracle byte for byte.

  parity.py <case> [--variant inst] [--root DIR] [--out JSON] [--modes off,on] [--no-determinism]

For one suite case it runs (or reuses, keyed by executable hash) the reference `serial` and the candidate
variant with savepoints OFF and ON (ON twice: the savepoint file itself must be deterministic), then compares
EVERY output file byte for byte (PRINT with its one time-stamp line masked) and checks the savepoint census
against counts derived independently (iterations from the serial PRINT, selection applied to the exported
visitation order).  The bit-preserving payloads (unformatted hotfile, binary block output) are named in the
proof.  Verdict PASS only if: all files equal in both modes, no file missing/extra, OFF wrote no savepoint
file, ON wrote the expected non-zero record counts, the two ON savepoint files are identical, every run ended
with status ok (exit code 0, the iteration count of the case manifest), and the branch census of the point-phase
records is consistent (every recorded task classified by the phases it wrote; structured cases must record at
least one task on the computed path).

For variant `audit` the modes are hooks off / hooks on (SWG_AUDIT) and the "records" are audit entries.

--srcphase (lane m1b-fixtures) adds a third mode `src`: the ON selection plus SWG_SP_SRCPHASE=1 (opt-in sub-source
records pt.src.* / pt.dspher.* / iter.stpc.in.*).  It must give the same output bytes, the same census of every
pre-existing record, and -- with the sub-source records taken out -- the same records (name, key, payload) as the ON
run, modulo values undefined in the oracle (quirk Q1); the census of the sub-source records themselves is
tests/m1b_fixtures/srccensus.py.
"""
import argparse, hashlib, json, os, re, subprocess, sys, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import caseman  # noqa: E402
import hostcfg  # noqa: E402

# savepoint selection used by the proof (ON mode)
SP_ENV = {"SWG_SP_FILE": "sp.swgsp", "SWG_SP_SWEEPSTATE": "1:2", "SWG_SP_ITERSTATE": "all", "SWG_SP_VISIT": "all",
          "SWG_SP_EVERY": "499,7", "SWG_SP_PT_ITERS": "1:2", "SWG_SP_PT_SWEEPS": "all"}
AUDIT_ENV = {"SWG_AUDIT": "1", "SWG_AUDIT_ITERS": "1:2"}
BINARY_EXT = (".hot", ".mat", ".vts", ".vtu", ".vtk")
SUB_PREFIX = ("pt.src.", "pt.dspher.", "iter.stpc.in.")   # SWG_SP_SRCPHASE=1 records (oracle/tools/swgsp.ftn90)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def masked_print(path):
    with open(path, "rb") as f:
        lines = f.read().split(b"\n")
    return b"\n".join(l for l in lines if b"Execution started at" not in l)


def run(case, variant, rundir, env_extra):
    """Run the case unless an ok run of the same executable and selection is already there."""
    exe = os.path.join(ROOT, "oracle", "build", variant, "swan.exe")
    if not os.path.exists(exe):
        sys.exit(f"[parity] variant {variant} is not built")
    rj = os.path.join(rundir, "run.json")
    if os.path.exists(rj):
        r = json.load(open(rj))
        want = {k: v for k, v in env_extra.items()}
        have = {k: v for k, v in r.get("env", {}).items() if k.startswith(("SWG_SP_", "SWG_AUDIT"))}
        if r["status"] == "ok" and r["exe_sha256"] == sha(exe) and have == want:
            return r
        sys.exit(f"[parity] stale run directory {rundir} (different executable/selection); use a fresh --root")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("SWG_SP_", "SWG_AUDIT"))}
    env.update(env_extra)
    p = subprocess.run([os.path.join(ROOT, "scripts", "run_case.sh"), case, variant, rundir], env=env,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if not os.path.exists(rj):
        sys.exit(f"[parity] run failed: {case} {variant}\n{p.stdout}")
    return json.load(open(rj))


def compare_outputs(ref, cand, rdir, cdir):
    files, ok = {}, True
    rf, cf = set(ref["outputs"]), set(cand["outputs"])
    for f in sorted(rf & cf):
        if f == "PRINT":
            eq = masked_print(os.path.join(rdir, f)) == masked_print(os.path.join(cdir, f))
            note = "time-stamp line 'Execution started at' masked"
        else:
            eq = ref["outputs"][f]["sha256"] == cand["outputs"][f]["sha256"]
            note = None
        files[f] = {"equal": bool(eq), "bytes": ref["outputs"][f]["bytes"], "ref_sha256": ref["outputs"][f]["sha256"],
                    "bit_preserving": f.endswith(BINARY_EXT)}
        if note:
            files[f]["note"] = note
        ok &= eq
    missing, extra = sorted(rf - cf), sorted(cf - rf)
    return files, missing, extra, ok and not missing and not extra


def expected_census(spfile, serial_run, kind):
    """Independent expectation for the savepoint census of the ON run."""
    from swgio import SwgspFile
    import numpy as np
    f = SwgspFile(spfile)
    c = f.census()["by_name"]
    n_iter = serial_run["iterations"]
    exp, got, notes = {}, {}, []
    exp["iter.log"] = exp["iter.opt"] = exp["iter.conv"] = exp["iter.pnums"] = n_iter
    if SP_ENV["SWG_SP_ITERSTATE"] == "all":
        exp["iter.AC2"] = exp["iter.COMPDA"] = n_iter
    else:                                                               # --sel SWG_SP_ITERSTATE=lo:hi
        ilo, ihi = (int(x) for x in SP_ENV["SWG_SP_ITERSTATE"].split(":"))
        exp["iter.AC2"] = exp["iter.COMPDA"] = max(0, min(ihi, n_iter) - max(ilo, 1) + 1)
    visits = f.find("visit")
    sweeps = sorted({(r.iter, r.sweep) for r in visits})
    if kind == "structured":
        exp["visit"] = 4 * n_iter
    else:
        exp["visit"] = len(sweeps)                                      # mesh: sweep count is dynamic
        if not (n_iter <= len(sweeps) <= 6 * n_iter):
            notes.append("implausible number of mesh sweeps")
    exp["sweep.ntask"] = exp["visit"]
    lo, hi = (int(x) for x in SP_ENV["SWG_SP_SWEEPSTATE"].split(":"))
    exp["sweep.AC2"] = exp["sweep.COMPDA"] = sum(1 for (it, sw) in sweeps if lo <= it <= hi)
    # point-phase tasks: apply the selection rule to the exported visitation order
    every, off = (int(x) for x in SP_ENV["SWG_SP_EVERY"].split(","))
    plo, phi = (int(x) for x in SP_ENV["SWG_SP_PT_ITERS"].split(":"))
    ntask_total, nsel = 0, 0
    for r in visits:
        n = r.shape[1]
        ntask_total += n
        nt = int(np.ravel(f.one("sweep.ntask", iter=r.iter, sweep=r.sweep).data())[0])
        if nt != n:
            notes.append(f"sweep.ntask {nt} != visit length {n} at iter {r.iter} sweep {r.sweep}")
        if plo <= r.iter <= phi:
            ranks = np.arange(1, n + 1)
            nsel += int(np.count_nonzero((ranks - off) % every == 0))
    if kind == "structured":
        exp["pt.entry.stencil"] = exp["pt.entry.AC2"] = exp["pt.entry.COMPDA"] = nsel
        exp["pt.exit.AC2"] = nsel
        if nsel == 0:
            notes.append("selection rule selected no task")
    for k in exp:
        got[k] = c.get(k, 0)
    ok = all(got[k] == exp[k] and exp[k] > 0 for k in exp) and not notes
    return {"expected": exp, "got": got, "tasks_visited": ntask_total, "point_tasks": nsel if kind == "structured" else 0,
            "records_total": f.census()["records"], "payload_bytes": f.census()["payload_bytes"],
            "notes": notes, "ok": bool(ok)}


# Point-phase records of SWOMPU (oracle/tools/instrument.py): the phases a task wrote tell which branch it took.
#   entry, exit            every recorded task (swancom1.ftn:3253 before the early returns, 2033 after the call)
#   psel, prosd            the task passed the early returns (slot 1 / dry target / missing upwind point, 3289-3300)
#   COMPUTED               the task had bins in the sweep (IF (IDTOT.GT.0), 3409): source terms, solve, limiter
#   pred                   first-guess predictor (LPREDT, 3471);  obst: obstacle block (3540)
#   conditional records inside a phase: pt.wind.WIND10.. only with IWIND >= 1, pt.intgrl.KTETA only with ISURF > 0
PT_COMPUTED = ("wind", "intgrl", "source", "action", "solpre", "solve", "rescale", "adddis", "limiter")
PT_OPTIONAL = ("pred", "obst", "src", "dspher")    # src / dspher: SWG_SP_SRCPHASE=1 only (option-conditional,
                                                   # checked per option by tests/m1b_fixtures/srccensus.py)
PT_CONDITIONAL = {"pt.wind.WIND10": "IWIND>=1", "pt.wind.THETAW": "IWIND>=1", "pt.wind.IDWMIN": "IWIND>=1",
                  "pt.wind.IDWMAX": "IWIND>=1", "pt.wind.ANYWND": "IWIND>=1", "pt.intgrl.KTETA": "ISURF>0"}


def branch_census(spfile):
    """Branch census of the point-phase records: per recorded task the path through SWOMPU, counted, and checked
    against the data the records hold (IDTOT of the task) - not only entry/exit counts.  This is the census at
    the level of SWOMPU's phases; branches INSIDE the called routines need the `cov` variant (open item)."""
    from collections import Counter, defaultdict
    import numpy as np
    from swgio import SwgspFile
    f = SwgspFile(spfile)
    path, names, idtot, notes = defaultdict(list), defaultdict(Counter), {}, []
    for r in f.records:
        if not r.name.startswith("pt."):
            continue
        ph = r.name.split(".")[1]
        t = (r.isolve, r.it, r.iter, r.sweep, r.rank)
        if not path[t] or path[t][-1] != ph:
            if ph in path[t]:
                notes.append(f"phase {ph} recorded twice for task {t}")
            path[t].append(ph)
        names[ph][r.name] += 1
        if r.name == "pt.psel.IDTOT":
            idtot[t] = int(np.ravel(r.data())[0])
    if not path:
        return {"tasks": 0, "paths": {}, "ok": True, "notes": ["no point-phase records (mesh solver: sweep-level records only)"]}
    tasks = {ph: {t for t, p in path.items() if ph in p} for ph in names}
    T = lambda ph: tasks.get(ph, set())
    computed = {t for t, n in idtot.items() if n > 0}
    if T("entry") != set(path) or T("exit") != set(path):
        notes.append("a recorded task lacks its entry or exit record")
    if T("psel") != T("prosd") or set(idtot) != T("psel"):
        notes.append("psel / prosd / IDTOT records do not cover the same tasks")
    for ph in PT_COMPUTED:
        if T(ph) != computed:
            notes.append(f"phase {ph}: {len(T(ph))} tasks, but {len(computed)} tasks have IDTOT > 0")
    for ph in PT_OPTIONAL:
        if ph == "dspher":      # DSPHER runs on every task past the early returns (swancom1.ftn:3398), bins or not
            if not T(ph) <= T("psel"):
                notes.append("phase dspher recorded for a task that returned early")
        elif not T(ph) <= computed:
            notes.append(f"phase {ph} recorded for a task without bins in the sweep")
    cond = {}
    for ph, c in names.items():
        for n, k in c.items():
            if n in PT_CONDITIONAL:
                cond[n] = {"records": k, "condition": PT_CONDITIONAL[n]}
            elif n.startswith(("pt.src.", "pt.dspher.")):
                cond[n] = {"records": k, "condition": "SWG_SP_SRCPHASE=1 and the option of the stage"}
            elif k != len(T(ph)):
                notes.append(f"{n}: {k} records for {len(T(ph))} tasks of phase {ph}")
    unknown = sorted(set(names) - set(PT_COMPUTED) - set(PT_OPTIONAL) - {"entry", "exit", "psel", "prosd"})
    if unknown:
        notes.append(f"phases without a rule: {unknown}")
    paths = Counter("+".join(p) for p in path.values())
    per_iter = defaultdict(Counter)
    for t, p in path.items():
        per_iter[t[2]]["computed" if t in computed else ("no-bin-in-sweep" if t in idtot else "early-return")] += 1
        for ph in PT_OPTIONAL:
            if ph in p:
                per_iter[t[2]][ph] += 1
    return {"tasks": len(path), "early_return": len(path) - len(idtot), "no_bin_in_sweep": len(idtot) - len(computed),
            "computed": len(computed), "optional_phases": {ph: len(T(ph)) for ph in PT_OPTIONAL},
            "phase_tasks": {ph: len(ts) for ph, ts in sorted(tasks.items())},
            "conditional_records": dict(sorted(cond.items())), "paths": dict(sorted(paths.items())),
            "per_iteration": {str(i): dict(sorted(c.items())) for i, c in sorted(per_iter.items())},
            "notes": notes[:20], "ok": not notes}


def recordwise(spa, spb):
    """Two savepoint files of the same executable differ: locate the records and decide whether every
    difference lies in an oracle value that is undefined in pristine SWAN (swgio.quirks, ORACLE_QUIRKS.md)."""
    from collections import Counter
    import numpy as np
    from swgio import SwgspFile, undefined_mask
    a, b = SwgspFile(spa), SwgspFile(spb)
    out = {"differing_records": {}, "quirks": {}, "unexplained_records": {}}
    same_structure = len(a.records) == len(b.records)
    diff, quirk, bad = Counter(), Counter(), Counter()
    if same_structure:
        for ra, rb in zip(a.records, b.records):
            if ra.name != rb.name or ra.key != rb.key or ra.nbytes != rb.nbytes:
                same_structure = False
                break
            xa, xb = ra.raw(), rb.raw()
            if np.array_equal(xa, xb):
                continue
            diff[ra.name] += 1
            mask, qid = undefined_mask(a, ra)
            if mask is None:
                bad[ra.name] += 1
                continue
            da = np.asarray(ra.data()).reshape(ra.shape, order="F")
            db = np.asarray(rb.data()).reshape(rb.shape, order="F")
            ne = da.view(np.uint32 if da.dtype.itemsize == 4 else np.uint64) != db.view(np.uint32 if db.dtype.itemsize == 4 else np.uint64)
            if np.any(ne & ~mask):
                bad[ra.name] += 1
            else:
                quirk[qid] += 1
    out["same_record_structure"] = bool(same_structure)
    out["differing_records"] = dict(diff)
    out["quirks"] = dict(quirk)
    out["unexplained_records"] = dict(bad)
    out["identical_outside_undefined_oracle_values"] = bool(same_structure and not bad)
    return out


def base_records_equal(sp_on, sp_src):
    """The SWG_SP_SRCPHASE=1 file without its sub-source records versus the default ON file: same records in the same
    order (name, key, shape, payload; sequence numbers differ by construction), payload differences allowed only in
    values undefined in the oracle (swgio.undefined_mask, quirk Q1)."""
    import numpy as np
    from swgio import SwgspFile, undefined_mask
    a = SwgspFile(sp_on)
    b = SwgspFile(sp_src)
    rb = [r for r in b.records if not r.name.startswith(SUB_PREFIX)]
    nsub = len(b.records) - len(rb)
    out = {"on_records": len(a.records), "src_records": len(b.records), "src_subsource_records": nsub,
           "on_subsource_records": sum(1 for r in a.records if r.name.startswith(SUB_PREFIX))}
    if len(a.records) != len(rb):
        out.update(same_structure=False, equal=False)
        return out
    diff, quirk, bad = 0, 0, 0
    for ra, rr in zip(a.records, rb):
        if ra.name != rr.name or ra.key != rr.key or ra.nbytes != rr.nbytes or tuple(ra.shape) != tuple(rr.shape):
            out.update(same_structure=False, equal=False, first_mismatch=[ra.name, rr.name])
            return out
        if ra.name == "file.header" or np.array_equal(ra.raw(), rr.raw()):
            continue
        diff += 1
        mask, _ = undefined_mask(a, ra)
        if mask is None:
            bad += 1
            continue
        da = np.asarray(ra.data()).reshape(ra.shape, order="F")
        db = np.asarray(rr.data()).reshape(rr.shape, order="F")
        ne = da.view(np.uint32 if da.dtype.itemsize == 4 else np.uint64) != db.view(np.uint32 if db.dtype.itemsize == 4 else np.uint64)
        if np.any(ne & ~mask):
            bad += 1
        else:
            quirk += 1
    out.update(same_structure=True, differing_records=diff, differing_only_in_undefined_values=quirk,
               unexplained_records=bad, equal=bool(bad == 0 and out["on_subsource_records"] == 0))
    return out


def record_digests(spfile):
    """Per-record digests of a savepoint file for the --lean comparison (the file itself can then be deleted):
    (name, key, shape, nbytes, sha256 of the payload with every UNDEFINED oracle value (swgio.undefined_mask, Q1)
    set to zero).  Two records are equal outside undefined values iff their digests are equal."""
    import numpy as np
    from swgio import SwgspFile, undefined_mask
    f = SwgspFile(spfile)
    out = []
    with open(spfile, "rb") as fh:
        for r in f.records:
            h = hashlib.sha256()
            if r.name == "file.header":
                h.update(b"file.header")            # sequence/time stamps of the header are not compared (as above)
            else:
                mask, _ = undefined_mask(f, r)
                if mask is None:
                    fh.seek(r.offset)
                    left = r.nbytes
                    while left > 0:
                        b = fh.read(min(left, 1 << 22))
                        h.update(b)
                        left -= len(b)
                else:
                    a = np.array(r.data(), order="F", copy=True).reshape(r.shape, order="F")
                    a[mask] = 0
                    h.update(a.tobytes(order="F"))
            out.append((r.name, tuple(r.key), tuple(r.shape), int(r.nbytes), h.hexdigest()))
    return out


def base_digests_equal(on_digests, sp_src):
    """--lean form of base_records_equal: the ON file is represented by record_digests (it was deleted after its
    checks); equality = same records in the same order and equal payload outside undefined oracle values."""
    b = [d for d in record_digests(sp_src)]
    rb = [d for d in b if not d[0].startswith(SUB_PREFIX)]
    out = {"on_records": len(on_digests), "src_records": len(b), "src_subsource_records": len(b) - len(rb),
           "on_subsource_records": sum(1 for d in on_digests if d[0].startswith(SUB_PREFIX)), "compared_by": "record digests"}
    if len(on_digests) != len(rb) or any(x[:4] != y[:4] for x, y in zip(on_digests, rb)):
        out.update(same_structure=False, equal=False)
        return out
    bad = sum(1 for x, y in zip(on_digests, rb) if x[4] != y[4])
    out.update(same_structure=True, unexplained_records=bad, equal=bool(bad == 0 and out["on_subsource_records"] == 0))
    return out


def defined_sha(spfile):
    """sha256 of a savepoint file with every UNDEFINED oracle value (swgio.undefined_mask: quirk Q1) set to zero,
    and the count of what was zeroed.  Unlike the file hash it is reproducible run to run and host to host where the
    oracle itself is undefined; for a file without undefined values it IS the file hash (records are hashed in file
    order, header and payload)."""
    import numpy as np
    from swgio import SwgspFile, undefined_mask
    from swgio.swgsp import HDR
    f = SwgspFile(spfile)
    h, masked = hashlib.sha256(), {}
    with open(spfile, "rb") as fh:
        for r in f.records:
            fh.seek(r.offset - HDR.itemsize)
            h.update(fh.read(HDR.itemsize))
            mask, qid = undefined_mask(f, r)
            if mask is None:
                left = r.nbytes
                while left > 0:
                    b = fh.read(min(left, 1 << 22))
                    h.update(b)
                    left -= len(b)
            else:
                a = np.array(r.data(), order="F", copy=True).reshape(r.shape, order="F")
                a[mask] = 0
                h.update(a.tobytes(order="F"))
                m = masked.setdefault(qid, {"records": 0, "elements": 0})
                m["records"] += 1
                m["elements"] += int(np.count_nonzero(mask))
    return h.hexdigest(), masked


def previous_proof(dst, new):
    """When a proof replaces a committed one made by ANOTHER candidate executable (other host, other compiler build),
    the replaced proof stays visible: its executables, host, savepoint hash, and whether a run of the new proof wrote
    exactly that file.  A proof replaced by one of the same executable hands its record on unchanged."""
    try:
        old = json.load(open(dst))
    except Exception:
        return None
    if old.get("case") != new["case"] or old.get("candidate", {}).get("variant") != new["candidate"]["variant"]:
        return None
    if old["candidate"].get("exe_sha256") == new["candidate"]["exe_sha256"]:
        return old.get("previous_proof")
    o, n = old["modes"].get("on", {}), new["modes"].get("on", {})
    mine = (n.get("savepoint_sha256"), n.get("determinism", {}).get("second_run_savepoint_sha256"))
    return {"utc": old.get("utc"), "host": old.get("host"), "verdict": old.get("verdict"),
            "reference_exe_sha256": old["reference"].get("exe_sha256"), "candidate_exe_sha256": old["candidate"].get("exe_sha256"),
            "candidate_compiler": old["candidate"].get("fingerprint", {}).get("compiler"),
            "records": o.get("records"), "savepoint_sha256": o.get("savepoint_sha256"),
            "savepoint_sha256_defined": o.get("savepoint_sha256_defined"),
            "savepoint_file_hash_reproduced_by_this_proof": bool(o.get("savepoint_sha256") and o.get("savepoint_sha256") in mine),
            "defined_hash_reproduced_by_this_proof": (None if not o.get("savepoint_sha256_defined")
                                                      else o["savepoint_sha256_defined"] == n.get("savepoint_sha256_defined")),
            "earlier": old.get("previous_proof")}


def audit_census(rundir):
    s = {}
    p = os.path.join(rundir, "swg_audit.summary")
    if os.path.exists(p):
        for line in open(p):
            k, v = line.split()
            s[k] = int(v)
    ok = s.get("entries", 0) > 0 and s.get("segments", 0) > 0
    return {"summary": s, "ok": bool(ok)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case")
    ap.add_argument("--variant", default="inst")
    ap.add_argument("--root", default=caseman.run_root())
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-determinism", action="store_true")
    ap.add_argument("--keep-second", action="store_true", help="keep the savepoint file of the determinism run")
    ap.add_argument("--srcphase", action="store_true", help="add mode `src` (SWG_SP_SRCPHASE=1, lane m1b-fixtures)")
    ap.add_argument("--sel", action="append", default=[], metavar="KEY=VAL",
                    help="override one key of the ON selection (SP_ENV), e.g. SWG_SP_SWEEPSTATE=1:1 (big decks)")
    ap.add_argument("--lean", action="store_true",
                    help="one savepoint file on disk at a time: each file is reduced to hashes / record digests and "
                         "deleted after its checks (determinism by file + defined hash, SRC vs ON by record digests)")
    a = ap.parse_args()
    for kv in a.sel:
        k, _, v = kv.partition("=")
        if k not in SP_ENV or not v:
            ap.error(f"--sel {kv}: unknown key or empty value")
        SP_ENV[k] = v
    case, V = a.case, a.variant
    m = caseman.manifest(case)
    exe = os.path.join(ROOT, "oracle", "build", V, "swan.exe")
    tag = sha(exe)[:10]
    is_audit = V.startswith("audit")
    on_env = dict(AUDIT_ENV if is_audit else SP_ENV)
    rdir = os.path.join(a.root, f"{case}-serial")
    ref = run(case, "serial", rdir, {})

    def status_ok(r):       # a run that did not end normally proves nothing, whatever its files look like
        return bool(r.get("status") == "ok" and r.get("exit_code") == 0 and r.get("iterations") == m["iterations"])
    out = {"case": case, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "host": hostcfg.host_info(),        # the machine these runs were made on (executables: reference / candidate)
           "reference": {"variant": "serial", "exe_sha256": ref["exe_sha256"], "iterations": ref["iterations"],
                         "status": ref.get("status"), "exit_code": ref.get("exit_code"), "run_ok": status_ok(ref)},
           "candidate": {"variant": V, "exe_sha256": sha(exe), "fingerprint": caseman.fingerprint(V)},
           "deck_sha256": m["deck_sha256"], "selection_on": on_env, "modes": {}}
    if a.sel or a.lean:
        out["selection_overrides"], out["lean"] = a.sel, bool(a.lean)
    verdict = status_ok(ref)
    modes = [("off", {}), ("on", on_env)]
    if a.srcphase and not is_audit:
        modes.append(("src", dict(on_env, SWG_SP_SRCPHASE="1")))
        out["selection_src"] = modes[-1][1]
    for mode, env in modes:
        cdir = os.path.join(a.root, f"parity-{V}-{tag}", f"{case}-{mode}")
        cand = run(case, V, cdir, env)
        files, missing, extra, ok = compare_outputs(ref, cand, rdir, cdir)
        res = {"files": files, "missing": missing, "extra": extra, "outputs_equal": bool(ok),
               "files_compared": len(files), "bit_preserving_compared": sorted(f for f in files if files[f]["bit_preserving"]),
               "wall_s": cand["wall_s"], "status": cand.get("status"), "exit_code": cand.get("exit_code"),
               "iterations": cand.get("iterations"), "run_ok": status_ok(cand)}
        ok = ok and res["run_ok"]
        sp = os.path.join(cdir, "sp.swgsp")
        if mode == "off":
            res["savepoint_file_written"] = os.path.exists(sp) or os.path.exists(os.path.join(cdir, "swg_audit.acc"))
            res["records"] = 0
            ok = ok and not res["savepoint_file_written"]
        elif is_audit:
            res["census"] = audit_census(cdir)
            res["records"] = res["census"]["summary"].get("entries", 0)
            ok = ok and res["census"]["ok"]
        else:
            if not os.path.exists(sp):
                res["census"] = {"ok": False, "notes": ["no savepoint file"]}
                ok = False
            else:
                res["census"] = expected_census(sp, ref, m["kind"])
                res["records"] = res["census"]["records_total"]
                res["savepoint_sha256"] = sha(sp)
                res["savepoint_sha256_defined"], res["undefined_values_zeroed_for_that_hash"] = defined_sha(sp)
                ok = ok and res["census"]["ok"]
                res["branch_census"] = branch_census(sp)
                ok = ok and res["branch_census"]["ok"] and (m["kind"] != "structured" or res["branch_census"]["computed"] > 0)
                if mode == "src":
                    on_sp = os.path.join(a.root, f"parity-{V}-{tag}", f"{case}-on", "sp.swgsp")
                    res["base_records_vs_on"] = (base_digests_equal(on_digests, sp) if a.lean
                                                 else base_records_equal(on_sp, sp))
                    ok = ok and res["base_records_vs_on"]["equal"] and res["base_records_vs_on"]["src_subsource_records"] > 0
                if a.lean and mode == "on":
                    on_digests = record_digests(sp) if a.srcphase else None
                    os.remove(sp)               # exact file: reduced to hashes / digests (--lean)
                    res["savepoint_file_removed_after_checks"] = True
                if not a.no_determinism and mode == "on":
                    c2dir = os.path.join(a.root, f"parity-{V}-{tag}", f"{case}-on2")
                    cand2 = run(case, V, c2dir, env)
                    sp2 = os.path.join(c2dir, "sp.swgsp")
                    _, _, _, ok2 = compare_outputs(ref, cand2, rdir, c2dir)
                    ok2 = ok2 and status_ok(cand2)
                    dj = os.path.join(c2dir, "determinism.json")
                    if os.path.exists(sp2):
                        s2 = sha(sp2)
                        det = {"second_run_savepoint_sha256": s2,
                               "savepoint_files_identical": s2 == res["savepoint_sha256"]}
                        if s2 != res["savepoint_sha256"] and a.lean:   # first file is gone: defined hashes decide
                            det["second_run_savepoint_sha256_defined"] = defined_sha(sp2)[0]
                            det["defined_hashes_identical"] = det["second_run_savepoint_sha256_defined"] == res["savepoint_sha256_defined"]
                            det["identical_outside_undefined_oracle_values"] = det["defined_hashes_identical"]
                        elif s2 != res["savepoint_sha256"]:
                            det.update(recordwise(sp, sp2))
                            det["second_run_savepoint_sha256_defined"] = defined_sha(sp2)[0]
                            det["defined_hashes_identical"] = det["second_run_savepoint_sha256_defined"] == res["savepoint_sha256_defined"]
                        else:
                            det["identical_outside_undefined_oracle_values"] = True
                        with open(dj, "w") as f:      # evidence survives the removal of the second file
                            json.dump({"first_run_savepoint_sha256": res["savepoint_sha256"], "result": det}, f, indent=1)
                    elif os.path.exists(dj) and json.load(open(dj))["first_run_savepoint_sha256"] == res["savepoint_sha256"]:
                        det = json.load(open(dj))["result"]   # reused run pair: comparison was done on the files
                        det["reused_comparison"] = True
                    else:
                        det = {"second_run_savepoint_sha256": None, "savepoint_files_identical": False,
                               "identical_outside_undefined_oracle_values": False}
                    det["second_run_outputs_equal"] = bool(ok2)
                    res["determinism"] = det
                    ok = ok and ok2 and det["identical_outside_undefined_oracle_values"] and det.get("defined_hashes_identical", True)
                    if os.path.exists(sp2) and not a.keep_second and det["identical_outside_undefined_oracle_values"]:
                        os.remove(sp2)          # exact file: second savepoint file of the determinism run
                if a.lean and mode == "src":
                    os.remove(sp)               # exact file (--lean)
                    res["savepoint_file_removed_after_checks"] = True
        if a.lean:                              # compared candidate outputs (hotfile = one AC2) are not kept either
            for d in (cdir, os.path.join(a.root, f"parity-{V}-{tag}", f"{case}-on2")) if mode == "on" else (cdir,):
                for fn in files:
                    if os.path.isfile(os.path.join(d, fn)):
                        os.remove(os.path.join(d, fn))
        res["verdict"] = "PASS" if ok else "FAIL"
        out["modes"][mode] = res
        verdict &= ok
    out["verdict"] = "PASS" if verdict else "FAIL"
    dst = a.out or os.path.join(ROOT, "tests", "oracle", "parity", f"{case}.json" if V == "inst" else f"{case}.{V}.json")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    out["previous_proof"] = previous_proof(dst, out)
    if out["previous_proof"] is None:
        del out["previous_proof"]
    with open(dst, "w") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    on = out["modes"]["on"]
    print(f"[parity] {case} {V}: {out['verdict']}  off: {out['modes']['off']['files_compared']} files "
          f"equal={out['modes']['off']['outputs_equal']}  on: equal={on['outputs_equal']} records={on.get('records')} "
          f"counts_ok={on.get('census', {}).get('ok')} deterministic={on.get('determinism', {}).get('savepoint_files_identical')} "
          f"modulo_undefined={on.get('determinism', {}).get('identical_outside_undefined_oracle_values')} "
          f"quirks={on.get('determinism', {}).get('quirks', {})}")
    return 0 if verdict else 1


if __name__ == "__main__":
    sys.exit(main())
