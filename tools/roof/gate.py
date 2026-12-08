#!/usr/bin/env python3
"""Pre-registered gate of lane m0-roof (dev-record; ADR-0003/ADR-0004). Run via scripts/gate_m0_roof.sh.

Builds everything from this checkout and writes <out>/gate.json. Exit 0 only if every check passes:
  hygiene     clean checkout (no dirty flag unless --allow-dirty for dev); committed constants clean & idle
  constants   every constant reproduced in two separate idle GPU lock holds within 3 % (best of repeats);
              every microbenchmark result checked against host; dead-work mutant caught
  bandwidth   60 % of nominal <= BW* <= nominal (nominal as the device reports it)
  counts      regenerated from fresh capsule (for source=capsule) or fresh 1-iter serial oracle MAT (for
              source=oracle-depth); normalized shape/options/census/benchmarks == committed counts; separate
              provenance check; exact capsule-vs-MAT census parity on Haringvliet; every count sourced;
              no zero-byte hoistable group (SOLMAT factorization coupled)
  bound       H <= L <= U on every row; H <= L <= measured wall time on probe & stationary transport B=1/8;
              held-out width validation passes; committed gates within 3 % of this run
  mutants     bytes x2, BW /2, rates /2, latency x2, SOLMAT coupling, width sensitivity, scoreability flip
  portability zero literals of this card in tools/roof
  disk        scripts/agent/disk_check.sh clean
Work files go to <out>/work and are deleted file by file; gate.json, the two hold records and comparison stay.

--cpu-replay HOLD1 HOLD2: 0 GPU commands. Skips the roofbench build and the two GPU lock holds and replays every other
check from two existing hold records (they must be clean, idle, fully checked and record bench_rc == integer 0);
constants, occupancy (card record + tests/perf/occupancy_synthetic.json re-derived with occ.cpp), counts,
bounds, mutants, portability and disk are recomputed on the CPU from this checkout.
"""
import argparse
import glob
import importlib.util
import os
import re
import shutil
import signal
import subprocess
import sys
import time



def load_sibling(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(os.path.dirname(os.path.abspath(__file__)), name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rj = load_sibling("roofjson")
TOL = 0.03
HEX64 = re.compile(r"^[0-9a-f]{64}$")


def sh(cmd, env=None, timeout=3600, cwd=None):
    e = dict(os.environ)
    e.update(env or {})
    p = subprocess.run(cmd, capture_output=True, text=True, env=e, timeout=timeout, cwd=cwd)
    return p.returncode, (p.stdout + p.stderr)


class Gate:
    def __init__(self, root, out):
        self.root, self.out, self.work = root, out, os.path.join(out, "work")
        self.checks, self.numbers = [], {}
        os.makedirs(self.work, exist_ok=True)

    def check(self, name, ok, details=""):
        self.checks.append({"name": name, "ok": bool(ok), "details": details})
        print("  %-48s %s  %s" % (name, "ok  " if ok else "FAIL", str(details)[:150]), flush=True)
        return bool(ok)

    def w(self, *p):
        return os.path.join(self.work, *p)

    def r(self, *p):
        return os.path.join(self.root, *p)


def rel(a, b):
    return abs(a - b) / min(abs(a), abs(b))


def normalized_counts(d):
    """Schema/case/shape/options/census/batch_rule/benchmarks (everything except volatile source metadata)."""
    return {k: d[k] for k in ("schema", "case", "shape", "options", "census", "batch_rule", "benchmarks") if k in d}


def check_source_provenance(src_obj, expected_kind):
    if not isinstance(src_obj, dict):
        return False, "missing source dict"
    if src_obj.get("kind") != expected_kind:
        return False, "kind %r != %r" % (src_obj.get("kind"), expected_kind)
    if not HEX64.match(str(src_obj.get("sha256", ""))):
        return False, "invalid sha256"
    if int(src_obj.get("bytes", 0)) <= 0:
        return False, "non-positive bytes"
    if expected_kind == "capsule":
        if src_obj.get("epoch") != "dispatch-entry" or not str(src_obj.get("producer", "")).startswith("libswg "):
            return False, "unexpected capsule epoch/producer"
    return True, "kind=%s sha256=%s.. bytes=%d" % (expected_kind, src_obj["sha256"][:12], src_obj["bytes"])


def make_capsule(g, swangpu, case, srcdir, deck, timeout=600):
    """Runs hosted CPU binary until it writes the dispatch-entry capsule of the first solve, then stops it."""
    run = g.w("run_" + case)
    if os.path.isdir(run):
        shutil.rmtree(run)
    os.makedirs(run)
    for f in os.listdir(srcdir):
        if os.path.isfile(os.path.join(srcdir, f)) and not f.endswith((".prt", ".tab", ".tbl", ".spc", ".mat", ".vts", ".vtu", ".m", ".txt")) and f != "norm_end":
            os.symlink(os.path.join(srcdir, f), os.path.join(run, f))
    if os.path.isdir(os.path.join(srcdir, "data")):
        os.symlink(os.path.join(srcdir, "data"), os.path.join(run, "data"))
    shutil.copy(os.path.join(srcdir, deck), os.path.join(run, "INPUT"))
    prefix = g.w("caps_" + case)
    cap = prefix + ".0001.swgc"
    if os.path.exists(cap):
        os.remove(cap)
    env = dict(os.environ, SWG_CAPSULE=prefix, SWG_BACKEND="cpu")
    cpus = os.environ.get("SWG_CPUS", "")
    cmd = ["nice", "-n", "19"] + (["taskset", "-c", cpus] if cpus else []) + [swangpu]
    with open(os.path.join(run, "stdout.txt"), "w") as so:
        p = subprocess.Popen(cmd, cwd=run, env=env, stdout=so, stderr=subprocess.STDOUT)
        t0, ok = time.time(), False
        while time.time() - t0 < timeout:
            time.sleep(1.0)
            if os.path.exists(cap):
                rc, o = sh([sys.executable, "-I", g.r("tests/core/capsule_check.py"), cap])
                if rc == 0 and '"valid": true' in o:
                    ok = True
                    break
            if p.poll() is not None:
                break
        if p.poll() is None:
            p.send_signal(signal.SIGTERM)
            try:
                p.wait(timeout=20)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
    if not ok and os.path.exists(cap):
        rc, o = sh([sys.executable, "-I", g.r("tests/core/capsule_check.py"), cap])
        ok = rc == 0 and '"valid": true' in o
    shutil.rmtree(run)
    return cap if ok else None


def make_oracle_mat(g, swan_exe, case, srcdir, deck, timeout=600):
    """Runs pristine serial oracle for 1 iteration appending BLOCK 'COMPGRID' ... DEPTH BOTLEV -> swg_depth.mat."""
    run = g.w("orun_" + case)
    if os.path.isdir(run):
        shutil.rmtree(run)
    os.makedirs(run)
    for f in os.listdir(srcdir):
        fp = os.path.join(srcdir, f)
        if os.path.isfile(fp) and not f.endswith((".prt", ".tab", ".tbl", ".spc", ".vts", ".vtu", ".m", ".txt")) and f != "norm_end":
            os.symlink(fp, os.path.join(run, f))
    if os.path.isdir(os.path.join(srcdir, "data")):
        os.symlink(os.path.join(srcdir, "data"), os.path.join(run, "data"))
    lines = open(os.path.join(srcdir, deck)).read().splitlines()
    out_lines, inserted = [], False
    for ln in lines:
        if not inserted and re.match(r"^\s*COMPUTE\b", ln, re.IGNORECASE):
            out_lines.append("NUM STOPC STAT 1")
            out_lines.append("BLOCK 'COMPGRID' NOHEAD 'swg_depth.mat' LAYOUT 3 DEPTH BOTLEV")
            inserted = True
        out_lines.append(ln)
    if not inserted:
        shutil.rmtree(run)
        return None
    with open(os.path.join(run, "INPUT"), "w") as fh:
        fh.write("\n".join(out_lines) + "\n")
    cpus = os.environ.get("SWG_CPUS", "")
    cmd = ["nice", "-n", "19"] + (["taskset", "-c", cpus] if cpus else []) + [swan_exe]
    rc, _o = sh(cmd, cwd=run, timeout=timeout)
    mat_src = os.path.join(run, "swg_depth.mat")
    mat_dst = g.w("depth_%s.mat" % case)
    ok = rc == 0 and os.path.exists(mat_src) and os.path.exists(os.path.join(run, "norm_end"))
    if ok:
        shutil.copy2(mat_src, mat_dst)
    shutil.rmtree(run)
    return mat_dst if ok else None


def hold_bench_rc_ok(d):
    """r3: a hold counts only if it records its benchmark exit status as the integer 0 (not bool, float, str, None)."""
    return isinstance(d, dict) and type(d.get("bench_rc")) is int and d["bench_rc"] == 0


def card_tokens(dev, arch):
    """Strings that would be literals of this card: model tokens, series token, architecture, and capability numbers."""
    raw = [t for t in re.split(r"[^A-Za-z0-9]+", dev["name"]) if t]
    pats = []
    for idx, tok in enumerate(raw):
        if any(ch.isdigit() for ch in tok):
            pats.append(r"(?<![0-9A-Za-z_.])%s(?![0-9A-Za-z_])" % re.escape(tok))
            if idx > 0 and len(raw[idx - 1]) >= 2 and raw[idx - 1].isalpha() and raw[idx - 1].isupper():
                pats.append(r"\b%s\b" % re.escape(raw[idx - 1]))
    for a in arch.split(";"):
        if a:
            pats += [r"sm_?%s\b" % a, r"compute_%s\b" % a, r"arch\w*\s*[=:]+\s*%s\b" % a]
    for k in ("shared_mem_per_block", "shared_mem_per_sm", "l2_cache_bytes", "total_mem", "clock_khz", "memory_clock_khz", "memory_bus_bits"):
        if k in dev and int(dev[k]) > 64:
            pats.append(r"(?<![0-9.])%d(?![0-9.])" % int(dev[k]))
    return list(dict.fromkeys(pats))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default=os.path.join(os.environ["SWG_DATA"], "m0-roof"))
    ap.add_argument("--allow-dirty", action="store_true", help="dev dry-run only; clean gate requires clean checkout")
    ap.add_argument("--cpu-replay", nargs=2, metavar=("HOLD1", "HOLD2"),
                    help="0 GPU commands: no roofbench build, no GPU hold; replay from two existing clean idle hold records")
    a = ap.parse_args()
    root = os.path.realpath(a.root)
    g = Gate(root, a.out)
    data = os.environ["SWG_DATA"]
    py = [sys.executable, "-I"]
    commit = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", root, "status", "--porcelain"], capture_output=True, text=True).stdout.strip())
    t_start = time.time()
    replay = a.cpu_replay is not None
    print("gate m0-roof at %s%s%s" % (commit[:12], " (dirty)" if dirty else "", " CPU REPLAY (0 GPU commands)" if replay else ""), flush=True)

    # ---------------------------------------------------------------- builds
    if replay:
        g.check("build.clean_checkout", (not dirty) or a.allow_dirty, "commit=%s dirty=%s (cpu replay: roofbench not built)" % (commit[:12], dirty))
        bench = None
    else:
        rc, o = sh([g.r("tools/roof/build.sh"), "--out", g.w("build")])
        binfo = rj.load(g.w("build", "build.json")) if rc == 0 else {}
        g.check("build.clean_checkout", (not dirty and "+dirty" not in binfo.get("commit", "")) or a.allow_dirty,
                "commit=%s dirty=%s" % (binfo.get("commit", "?"), dirty))
        g.check("build.roofbench_native_no_ptx", rc == 0, o.strip().splitlines()[-1] if o.strip() else "")
        g.check("build.newest_architecture_compiles", "compiled" in binfo.get("portability_check", ""), binfo.get("portability_check", ""))
        bench = g.w("build", "roofbench")

    # ---------------------------------------------------------------- counts: capsule & oracle-depth + cross-check
    cases = rj.load(g.r("tests/perf/cases.json"))["cases"]
    need_capsule = any(c.get("source") == "capsule" for c in cases)
    need_oracle = any(c.get("source") == "oracle-depth" or ("grid" in c and c.get("source") == "capsule") for c in cases)

    swan_oracle = g.r("oracle/build/serial/swan.exe")
    if need_oracle:
        if not os.path.exists(swan_oracle):
            rc, o = sh([g.r("scripts/build_oracle.sh"), "serial"])
        else:
            rc, o = 0, "existing serial oracle"
        g.check("build.serial_oracle", rc == 0 and os.path.exists(swan_oracle), o.strip().splitlines()[-1] if o.strip() else "")

    swangpu = g.r("build/cpu/host/swangpu")
    if need_capsule:
        if not os.path.isdir(g.r("external/swan4151/swan4151")):
            sh([g.r("scripts/fetch_swan.sh")])
        rc, o = sh([g.r("scripts/build.sh"), "cpu"])
        g.check("build.hosted_binary", rc == 0 and os.path.exists(swangpu), o.strip().splitlines()[-1] if o.strip() else "")

    for c in cases:
        cname = c["case"]
        kind = c.get("source", "capsule")
        src = c["dir"].replace("$ROOT", root).replace("$SWG_DATA", data)
        committed_path = g.r("tests/perf/counts_%s.json" % cname)
        committed_obj = rj.load(committed_path) if os.path.exists(committed_path) else None
        fresh = g.w("counts_%s.json" % cname)
        if kind == "capsule":
            cap = make_capsule(g, swangpu, cname, src, c["deck"]) if os.path.exists(swangpu) and os.path.isdir(src) else None
            if not cap:
                g.check("counts.%s.reproduced" % cname, False, "no capsule from %s" % src)
                continue
            rc, o = sh(py + [g.r("tools/roof/counts.py"), "--capsule", cap, "--case", cname, "--out", fresh])
            os.remove(cap)
        elif kind == "oracle-depth":
            mat = make_oracle_mat(g, swan_oracle, cname, src, c["deck"]) if os.path.exists(swan_oracle) and os.path.isdir(src) else None
            if not mat:
                g.check("counts.%s.reproduced" % cname, False, "no oracle MAT from %s" % src)
                continue
            rc, o = sh(py + [g.r("tools/roof/counts.py"), "--oracle-mat", mat, "--cases", g.r("tests/perf/cases.json"), "--case", cname, "--out", fresh])
            os.remove(mat)
        else:
            g.check("counts.%s.reproduced" % cname, False, "unknown source kind %r" % kind)
            continue

        same, prov_ok, prov_msg = False, False, ""
        if rc == 0 and committed_obj is not None:
            fresh_obj = rj.load(fresh)
            same = normalized_counts(fresh_obj) == normalized_counts(committed_obj)
            p1, m1 = check_source_provenance(fresh_obj.get("source"), kind)
            p2, m2 = check_source_provenance(committed_obj.get("source"), kind)
            sha_match = (kind != "oracle-depth") or (fresh_obj["source"]["sha256"] == committed_obj["source"]["sha256"])
            prov_ok = p1 and p2 and sha_match
            prov_msg = "%s; sha_match=%s" % (m1, sha_match)
            g.numbers["counts." + cname] = {k: committed_obj["census"]["iteration"][k]
                                            for k in ("tasks", "computing", "dry", "computing_points", "wet_points", "sector_bins", "levels", "chain_depth")}
            os.remove(fresh)
        g.check("counts.%s.reproduced_%s" % (cname, kind.replace("-", "_")), same, o.strip()[:140])
        g.check("counts.%s.provenance" % cname, prov_ok, prov_msg)

        # Cross-check: whenever a capsule case also has a grid/options entry, verify exact capsule-vs-MAT census parity!
        if kind == "capsule" and "grid" in c and os.path.exists(swan_oracle) and committed_obj is not None:
            mat = make_oracle_mat(g, swan_oracle, cname + "_xcheck", src, c["deck"])
            xout = g.w("xcheck_%s.json" % cname)
            xok, xmsg = False, "oracle MAT failed"
            if mat:
                xrc, xo = sh(py + [g.r("tools/roof/counts.py"), "--oracle-mat", mat, "--cases", g.r("tests/perf/cases.json"),
                                   "--case", cname, "--census-only", "--out", xout])
                os.remove(mat)
                if xrc == 0:
                    xobj = rj.load(xout)
                    os.remove(xout)
                    xok = all(xobj[k] == committed_obj[k] for k in ("shape", "options", "census"))
                    xmsg = "exact shape/options/census parity (computing_points=%d)" % xobj["census"]["iteration"]["computing_points"] if xok else "MISMATCH"
                else:
                    xmsg = xo.strip()[:140]
            g.check("counts.%s.capsule_vs_oracle_mat_parity" % cname, xok, xmsg)

    # ---------------------------------------------------------------- constants: two separate idle lock holds
    holds = []
    for i in (1, 2):
        if replay:
            h = os.path.realpath(a.cpu_replay[i - 1])
            rc = 0
        else:
            h = os.path.join(g.out, "gate_hold_%d.json" % i)
            if os.path.exists(h):
                os.remove(h)
            rc, o = sh([g.r("scripts/gpu_run.sh"), "--label", "m0-roof", "--timeout", "1800", "--", sys.executable, "-I", g.r("tools/roof/roof.py"),
                        "measure", "--bench", bench, "--out", h], timeout=4 * 3600)
        have_h = os.path.exists(h)
        d = rj.load(h) if have_h else {}
        # r3: the hold's own recorded benchmark exit status must be the integer 0 (live and replay): missing, None, bool,
        # float, str or nonzero are a failed benchmark, the hold is not used.
        brc_ok, brc = hold_bench_rc_ok(d), d.get("bench_rc", "<missing>")
        ok = rc == 0 and have_h and brc_ok
        gb = d.get("gpu_before", {})
        g.check("constants.hold%d.idle_gpu" % i, have_h and bool(gb.get("idle")),
                "util=%s%% other_apps=%s desktop=%d" % (gb.get("utilization_pct"), gb.get("other_compute_apps"), len(gb.get("desktop_apps", []))))
        fc = d.get("failed_checks")
        g.check("constants.hold%d.all_results_checked" % i, ok and type(fc) is int and fc == 0,
                "%d results, %s failed checks, bench_rc=%r%s, %.0f s" % (len(d.get("results", [])), fc, brc,
                                                                      "" if brc_ok else " (not the integer 0: failed benchmark)", d.get("bench_seconds", 0)))
        ok = ok and type(fc) is int and fc == 0
        g.check("mutants.hold%d.dead_work_caught" % i, have_h and d.get("selftest_mutants", 0) >= 1 and d.get("selftest_mutants_caught") == d.get("selftest_mutants"),
                "%s of %s" % (d.get("selftest_mutants_caught"), d.get("selftest_mutants")))
        if replay:
            g.check("constants.hold%d.clean_build" % i, have_h and "+dirty" not in str(d.get("build", "")), "%s: build %s" % (os.path.basename(h), str(d.get("build", "?"))[:60]))
        if ok:
            holds.append(h)
        if i == 1 and not replay:
            time.sleep(15)
    # r3 negative: the recorded exit status of a hold must be the integer 0 — one-field mutations of hold 1 are refused
    h1 = os.path.realpath(a.cpu_replay[0]) if replay else os.path.join(g.out, "gate_hold_1.json")
    if os.path.exists(h1):
        d1 = rj.load(h1)
        muts = {"1": 1, "false": False, "'0'": "0", "None": None, "0.0": 0.0, "missing": KeyError}
        refused = []
        for lbl, v in muts.items():
            e = dict(d1)
            if v is KeyError:
                e.pop("bench_rc", None)
            else:
                e["bench_rc"] = v
            refused.append((lbl, not hold_bench_rc_ok(e)))
        g.check("constants.hold_bench_rc_negatives_refused", all(r for _l, r in refused) and hold_bench_rc_ok(dict(d1, bench_rc=0)),
                "bench_rc " + ", ".join("%s->%s" % (l, "refused" if r else "ACCEPTED") for l, r in refused) + "; int 0 accepted")
    if replay and len(holds) == 2:
        g.check("constants.replay_holds_distinct", os.path.realpath(holds[0]) != os.path.realpath(holds[1])
                and rj.load(holds[0]).get("utc") != rj.load(holds[1]).get("utc"), "two separate hold records")
    if len(holds) == 2:
        cmpf = os.path.join(g.out, "gate_compare.json")
        rc, o = sh(py + [g.r("tools/roof/roof.py"), "compare", holds[0], holds[1], "--tol", str(TOL), "--out", cmpf])
        c = rj.load(cmpf)
        g.numbers["constants"] = {"count": c["constants"], "worst_rel_diff": c["worst_rel_diff"], "outside": c["outside"]}
        g.check("constants.reproduced_two_holds_3pct", rc == 0, o.strip()[:200])
        rc, o = sh(py + [g.r("tools/roof/roof.py"), "constants", holds[0], holds[1], "--out", g.w("constants_<card>.json")])
        card = o.strip().splitlines()[-1] if rc == 0 else None
        g.check("constants.derived", rc == 0, o.strip()[:140])
    else:
        card = None
    if card:
        const = rj.load(g.w("constants_%s.json" % card))
        d, dev = const["derived"], const["device"]
        g.numbers["card"] = dev["name"]
        g.numbers["bw_star_GBps"] = d["bw_star_bytes_per_s"] / 1e9
        g.numbers["bw_rw_coalesced_GBps"] = d["bw_rw_coalesced_bytes_per_s"] / 1e9
        g.numbers["bw_nominal_GBps"] = d["bw_nominal_bytes_per_s"] / 1e9
        g.numbers["bw_star_over_nominal"] = d["bw_star_over_nominal"]
        g.numbers["t_sync_on_device_us"] = d["t_sync_on_device_s"] * 1e6
        g.numbers["t_grid_barrier_us"] = d["t_grid_barrier_s"] * 1e6
        g.check("bandwidth.bw_star_le_nominal", d["bw_star_bytes_per_s"] <= d["bw_nominal_bytes_per_s"],
                "%.1f GB/s (%s) vs nominal %.1f GB/s" % (d["bw_star_bytes_per_s"] / 1e9, d["bw_star_kind"], d["bw_nominal_bytes_per_s"] / 1e9))
        g.check("bandwidth.bw_star_ge_60pct_nominal", d["bw_star_over_nominal"] >= 0.60, "%.1f %%" % (100 * d["bw_star_over_nominal"]))
        g.check("constants.class_model_is_lower_bound", all(v["ratio"] >= d["class_model_factor"] for v in d["class_additivity"].values()),
                "measured bodies / sum of class costs: " + ", ".join("%.2f" % v["ratio"] for v in d["class_additivity"].values()))
        committed = g.r("tests/perf/constants_%s.json" % card)
        if g.check("constants.committed_file_for_this_card", os.path.exists(committed), "tests/perf/constants_%s.json" % card):
            cc = rj.load(committed)
            g.check("constants.committed_clean_and_idle",
                    ("+dirty" not in cc.get("build", "")) and all(h.get("gpu_before", {}).get("idle") for h in cc.get("holds", [])),
                    cc.get("build", "")[:100])
            worst, name = 0.0, ""
            for k, v in const["best_s_per_unit"].items():
                if k in cc["best_s_per_unit"] and rel(v, cc["best_s_per_unit"][k]) > worst:
                    worst, name = rel(v, cc["best_s_per_unit"][k]), k
            missing = sorted(set(const["best_s_per_unit"]) ^ set(cc["best_s_per_unit"]))
            g.check("constants.committed_within_3pct_of_this_run", worst <= TOL and not missing,
                    "worst %.2f %% (%s)%s" % (100 * worst, name, " missing " + str(missing) if missing else ""))
            rc_s, o_s = sh(py + [g.r("tools/roof/roof.py"), "occupancy-synthetic", "--fixture", g.r("tests/perf/occupancy_synthetic.json"), "--check"])
            g.check("constants.occupancy_synthetic_fixture_reproduced", rc_s == 0, o_s.strip().splitlines()[-1][:140] if o_s.strip() else "")
            occ_ok = isinstance(dev.get("occupancy"), dict) and dev.get("occupancy") == cc["device"].get("occupancy")
            g.check("constants.occupancy_record_reproduced", occ_ok,
                    "%s, %d vendor probes" % (dev.get("occupancy", {}).get("source", "missing"), len(dev.get("occupancy", {}).get("probes_threads_regs_smem", {}))))

        # ------------------------------------------------------------ horizon H and architectural (L, U)
        counts = sorted(glob.glob(g.r("tests/perf/counts_*.json")))
        measured = g.r("tests/perf/measured_%s.json" % card)
        gates = g.w("gates_%s.json" % card)
        rc, o = sh(py + [g.r("tools/roof/topt.py"), "gates", "--constants", g.w("constants_%s.json" % card), "--counts"] + counts +
                   (["--measured", measured] if os.path.exists(measured) else []) + ["--out", gates])
        G = rj.load(gates) if os.path.exists(gates) else {
            "benchmarks": [], "unsourced_counts": ["no output"], "invalid_counts": ["no output"], "artifact_problems": ["no output"],
            "lower_bound_violations": ["no output"], "width_validation": {"validated": False}}
        g.check("counts.every_count_sourced", not G["unsourced_counts"], "; ".join(G["unsourced_counts"])[:150] or "%d rows" % len(G["benchmarks"]))
        g.check("counts.structure_units_items_solmat_exact", "invalid_counts" in G and not G["invalid_counts"],
                "; ".join(G.get("invalid_counts", ["missing"]))[:150] or "census rows, unit identities, complete item vectors, exact SOLMAT coupling")
        g.check("bound.measured_artifacts_sha256_and_values_verified", "artifact_problems" in G and not G["artifact_problems"]
                and all(m.get("artifact_verified") is True for r in G["benchmarks"] for m in r["measured"]),
                "; ".join(G.get("artifact_problems", ["missing"]))[:150] or "%d measured rows" % sum(len(r["measured"]) for r in G["benchmarks"]))
        g.check("bound.every_row_unscoreable_no_verifier", bool(G["benchmarks"]) and all(
            r["scoreable"] is False and r["arch_bound"]["scoreable"] is False and r["prod_profile"]["scoreable"] is False
            and r["arch_bound"]["gate_committed_s"] is None for r in G["benchmarks"]), "%d rows" % len(G["benchmarks"]))
        wv = G.get("width_validation", {})
        g.check("bound.width_validation_heldout", bool(wv.get("validated")),
                "max_rel_err=%.2f%% unc=%.2f%%" % (100 * wv.get("heldout_max_rel_error", 1.0), 100 * wv.get("uncertainty_rel", 1.0)))
        rows = [r for r in G["benchmarks"] if r["measured"]]
        need = {("probe", 1), ("probe", 8), ("transport", 1), ("transport", 8)}
        have = {(r["benchmark"], r["batch"]) for r in rows}
        g.check("bound.measured_wall_times_present", need <= have, "measured rows: " + ", ".join("%s B=%d" % x for x in sorted(have)))
        g.check("bound.H_le_L_le_every_measured_wall_time", rc == 0 and not G["lower_bound_violations"] and rows,
                "; ".join("%s/%s B=%d: H=%.3f L=%.3f <= %.2f ms" % (r["case"], r["benchmark"], r["batch"],
                                                                    1e3 * r["horizon"]["h_s"], 1e3 * r["arch_bound"]["l_s"],
                                                                    1e3 * m["seconds_per_iteration"])
                          for r in rows for m in r["measured"])[:400])
        hier_ok = all(
            r["horizon"]["on_chip_carry_bytes"] == 0.0
            and r["horizon"]["h_s"] <= r["arch_bound"]["l_s"] * (1.0 + 1e-9)
            and r["arch_bound"]["u_s"] is not None
            and r["arch_bound"]["l_s"] <= r["arch_bound"]["u_s"] * (1.0 + 1e-9)
            and r["status"] == "unscoreable"
            and "analytical_witness_unverified_no_trace" in r["arch_bound"]["gap_terms"]
            and r["horizon"]["binding"] in ("t_mem", "t_arith", "t_path")
            for r in G["benchmarks"]
        )
        g.check("bound.hierarchy_H_le_L_le_U_zero_carry", hier_ok and bool(G["benchmarks"]), "%d rows" % len(G["benchmarks"]))
        g.numbers["width_validation"] = {"validated": wv.get("validated"), "heldout_max_rel_error": wv.get("heldout_max_rel_error"),
                                         "uncertainty_rel": wv.get("uncertainty_rel")}
        g.numbers["benchmarks"] = [
            {"case": r["case"], "benchmark": r["benchmark"], "batch": r["batch"], "status": r["status"],
             "horizon_h_s": r["horizon"]["h_s"], "arch_l_s": r["arch_bound"]["l_s"],
             "bulk_sync_l_s": r["arch_bound"]["subclasses"]["bulk_sync"]["l_s"],
             "arch_u_s": r["arch_bound"]["u_s"],
             "adr_1p5x_s": r["arch_bound"]["adr_four_sweep_comparator"]["t_1p5x_sweep_only_s"],
             "gap_terms": r["arch_bound"]["gap_terms"]}
            for r in G["benchmarks"]
        ]
        cg = g.r("tests/perf/gates_%s.json" % card)
        if g.check("bound.committed_gates_for_this_card", os.path.exists(cg), "tests/perf/gates_%s.json" % card):
            C = {(r["case"], r["benchmark"], r["batch"]): r for r in rj.load(cg)["benchmarks"]}
            worst = 0.0
            for r in G["benchmarks"]:
                key = (r["case"], r["benchmark"], r["batch"])
                if key not in C or "horizon" not in C[key] or "arch_bound" not in C[key]:
                    worst = 9.0
                else:
                    c_r = C[key]
                    if r["arch_bound"]["u_s"] is None or c_r["arch_bound"]["u_s"] is None:
                        worst = 9.0
                    else:
                        worst = max(worst,
                                    rel(r["horizon"]["h_s"], c_r["horizon"]["h_s"]),
                                    rel(r["arch_bound"]["l_s"], c_r["arch_bound"]["l_s"]),
                                    rel(r["arch_bound"]["u_s"], c_r["arch_bound"]["u_s"]))
            g.check("bound.committed_gates_within_3pct_of_this_run", worst <= TOL and len(C) == len(G["benchmarks"]),
                    "worst %.2f %% over %d rows" % (100 * worst, len(C)))
        rc, o = sh(py + [g.r("tools/roof/topt.py"), "selftest", "--constants", g.w("constants_%s.json" % card), "--counts"] + counts + ["--out", g.w("selftest.json")])
        g.check("mutants.bound_moves_by_predicted_factor", rc == 0, o.strip()[-120:])
        st = rj.load(g.w("selftest.json")) if os.path.exists(g.w("selftest.json")) else {"mutants": 0, "as_predicted": 0}
        g.numbers["mutants"] = {"bound": st["mutants"], "as_predicted": st["as_predicted"]}

        # ------------------------------------------------------------ portability: zero literals of this card
        pats = card_tokens(dev, os.environ.get("SWG_CUDA_ARCH", ""))
        hits = []
        for f in sorted(glob.glob(g.r("tools/roof/*"))):
            if os.path.isfile(f):
                for n, line in enumerate(open(f, errors="replace"), 1):
                    for p in pats:
                        if re.search(p, line, re.IGNORECASE):
                            hits.append("%s:%d: %s" % (os.path.basename(f), n, line.strip()[:60]))
        g.check("portability.no_literal_of_this_card_in_tools_roof", not hits,
                "; ".join(hits[:4]) or "%d patterns from the device record, 0 hits" % len(pats))
        for f in (gates, g.w("selftest.json"), g.w("constants_%s.json" % card)):
            if os.path.exists(f):
                shutil.copy(f, os.path.join(g.out, "gate_" + os.path.basename(f)))
                os.remove(f)

    # ---------------------------------------------------------------- clean up, disk
    for f in ("roofbench", "roofbench.o", "roofmix_strict.o", "roofmix_fma.o", "build.json") if not replay else ():
        if os.path.exists(g.w("build", f)):
            os.remove(g.w("build", f))
    for d in (g.w("build"), g.work):
        try:
            os.rmdir(d)
        except OSError:
            pass
    rc, o = sh([g.r("scripts/agent/disk_check.sh")])
    mine = [l for l in o.splitlines() if "VIOLATION" in l and "m0-roof" in l]
    g.check("disk.lane_clean", not mine and not os.path.isdir(g.work), (mine[0] if mine else o.strip().splitlines()[0])[:150])
    g.numbers["disk_check_rc"] = rc
    g.numbers["disk_check_other_violations"] = [l.strip() for l in o.splitlines() if "VIOLATION" in l and "m0-roof" not in l]

    ok = all(c["ok"] for c in g.checks)
    out = {"lane": "m0-roof", "gate": "scripts/gate_m0_roof.sh", "commit": commit, "dirty": dirty, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "mode": "cpu_replay" if replay else "full", "gpu_commands": 0 if replay else 2,
           "replayed_holds": [{"path": h, "sha256": __import__("hashlib").sha256(open(h, "rb").read()).hexdigest()} for h in holds] if replay else None,
           "seconds": time.time() - t_start, "pass": ok, "checks_total": len(g.checks), "checks_ok": sum(1 for c in g.checks if c["ok"]),
           "numbers": g.numbers, "checks": g.checks}
    rj.dump(out, os.path.join(g.out, "gate.json"))
    print("gate m0-roof: %s %d/%d checks -> %s" % ("PASS" if ok else "FAIL", out["checks_ok"], out["checks_total"], os.path.join(g.out, "gate.json")))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
