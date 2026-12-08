#!/usr/bin/env python3
"""Score the m2-roi-extract gate (scripts/gate_m2_roi.sh) from its work directory -> gate.json.

  gate_score.py <work_dir> <gate.json>

Every criterion is pre-registered here (lane contract dev-record, ADR-0005 §2.4):
  static     every roi_kernel STACK 0 / LOCAL 0, no nonzero ptxas spill, no PTX, exported ABI == SWG_ROI_API list
  unit       roi_unit cpu-asan (--cpu-only) and cuda pass, 0 failed tests, cuda ran, cuda U8 cross-stream ordering
             ran (checked > 0, failed 0)
  oracle     7 fixtures (pristine serial SWAN 41.51 vs extractor): cpu-asan O1..O4 and cuda C1..C3 all 0 mismatched,
             every check compared > 0, CUDA batch B >= 2 compared against singles (B = 64 where VRAM allows)
  mutants    unmutated control passes, every required mutant killed, >= 5 killed
  python     test_python --cuda: all tests pass, P4 (cuda) ran, P7 lifetime/bounds (cpu) and P8 streams/lifetime
             (cuda) ran and passed (Block-2 review Class-A closures)
  bench      FIX-WD-5 / TNF-MART-5 / TNF-MEDA-10 at B = 1 and 64, both AC2 layouts; zero file I/O over the timed loops
Exit 0 iff all pass.  Numbers are [M] (measured by this gate run).
"""
import json, os, sys

FIXTURES = ["surfspot_a", "surfspot_a_inrhog", "surfspot_b", "surfspot_b_naut", "wcap_calm", "haringvliet01",
            "canairy_parent"]
CPU_CHECKS = ["O1_cpu_eq_swan_serial", "O2_cpu_batch_eq_singles", "O3_cpu_freqfast_eq_dirfast", "O4_cpu_sparse_eq_swoina"]
CUDA_CHECKS = CPU_CHECKS + ["C1_cuda_b1_eq_cpu", "C2_cuda_batch_eq_singles_eq_cpu", "C3_cuda_counters"]
PROFILES = ["FIX-WD-5", "TNF-MART-5", "TNF-MEDA-10"]


def load(path):
    with open(path) as f:
        return json.load(f)


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    work, outp = sys.argv[1], sys.argv[2]
    res = os.path.join(work, "res")
    fails = []
    g = {"format": "swg-gate-m2-roi-1", "lane": "m2-roi-extract",
         "commit": open(os.path.join(work, "commit")).read().strip(),
         "dirty_files": int(open(os.path.join(work, "dirty")).read().strip()),
         "serial_oracle_sha256": None, "inst_oracle_sha256": open(os.path.join(res, "inst_sha256")).read().strip()}
    if g["dirty_files"]:
        fails.append("dirty checkout")

    st = load(os.path.join(res, "static.json"))
    g["static"] = st
    if st["stack_local_nonzero"] or st["nonzero_spills"] or st["ptx_files"] or st["abi_mismatch"] or st["roi_kernels"] < 1:
        fails.append("static")

    g["unit"] = {}
    for k in ("asan", "cuda"):
        u = load(os.path.join(res, f"unit_{k}.json"))
        ok = u["pass"] and u["failed_tests"] == 0 and (k == "asan" or u["cuda"] is True)
        if k == "cuda":
            u8 = u["tests"].get("U8_cuda_cross_stream_ordering", {})
            ok = ok and u8.get("checked", 0) > 0 and u8.get("failed", 1) == 0
        g["unit"][k] = {"pass": ok, "tests": len(u["tests"]),
                        "checked": sum(t.get("checked", 0) for t in u["tests"].values())}
        if not ok:
            fails.append(f"unit_{k}")

    g["oracle"], tot = {}, {"O1_node_values": 0, "compared_total": 0, "mismatched_total": 0}
    for t in FIXTURES:
        a = load(os.path.join(res, f"oracle_asan_{t}.json"))
        c = load(os.path.join(res, f"oracle_cuda_{t}.json"))
        meta = load(os.path.join(res, f"meta_{t}.json"))
        if g["serial_oracle_sha256"] is None:
            g["serial_oracle_sha256"] = meta.get("proof", {}).get("serial_exe_sha256")
        e = {"grid": a["grid"], "states": a["states"], "n_roi": a["n_roi"], "nqty": a["nqty"],
             "census_final_state": a["census_final_state"], "cuda_batch": c.get("cuda_batch"), "checks": {}}
        ok = a["pass"] and c["pass"] and c["cuda"] == "ran" and a["total_mismatched"] == 0 and c["total_mismatched"] == 0
        for name, d, need in (("asan", a, CPU_CHECKS), ("cuda", c, CUDA_CHECKS)):
            for k in need:
                ch = d["checks"].get(k)
                if ch is None or ch["compared"] <= 0 or ch["mismatched"] != 0:
                    ok = False
                    fails.append(f"{t}:{name}:{k}")
                    continue
                e["checks"][f"{name}.{k}"] = [ch["compared"], ch["mismatched"]]
                tot["compared_total"] += ch["compared"]
                tot["mismatched_total"] += ch["mismatched"]
        if (c.get("cuda_batch") or 0) < 2:
            ok = False
            fails.append(f"{t}: cuda batch < 2")
        tot["O1_node_values"] += a["checks"]["O1_cpu_eq_swan_serial"]["compared"]
        e["pass"] = ok
        g["oracle"][t] = e
        if not ok and f"{t}:oracle" not in fails:
            fails.append(f"{t}:oracle")
    g["oracle_totals"] = tot

    m = load(os.path.join(res, "mutants.json"))
    g["mutants"] = {"control_pass": m["control_pass"], "killed": m["killed"], "total": len(m["mutants"]),
                    "survived": m["survived"], "required_killed": m["required_killed"], "pass": m["pass"]}
    if not (m["pass"] and m["killed"] >= 5):
        fails.append("mutants")

    p = load(os.path.join(res, "python.json"))
    g["python"] = {"pass": p["pass"], "tests": {k: v["pass"] for k, v in p["tests"].items()}}
    if not (p["pass"] and all(p["tests"].get(t, {}).get("pass") for t in
                              ("P4_cuda_python", "P7_lifetime_bounds_cpu", "P8_cuda_streams_lifetime"))):
        fails.append("python")

    b = load(os.path.join(res, "bench.json"))
    runs, io_ok = [], True
    for r in b["runs"]:
        d, bl = r["io_delta"], r["io_self_baseline"]
        zero = (d["wchar"] == 0 and d["read_bytes"] == 0 and d["write_bytes"] == 0 and d["syscw"] == bl["syscw"] == 0
                and d["syscr"] == bl["syscr"])
        io_ok &= zero
        runs.append({k: r[k] for k in ("profile", "B", "ac2_layout", "layout", "n_roi", "extract_ms_median",
                                       "extract_plus_download_ms_median", "q_bytes", "achieved_GBps")} | {"zero_file_io": zero})
    have = {(r["profile"], r["B"], r["ac2_layout"]) for r in b["runs"]}
    want = {(pf, B, lay) for pf in PROFILES for B in (1, 64) for lay in ("dir_fast", "freq_fast")}
    g["bench"] = {"device": b["device"], "sm": b["sm"], "reps": b["reps"], "zero_file_io": io_ok, "runs": runs,
                  "missing": sorted(map(list, want - have))}
    if not io_ok or want - have:
        fails.append("bench")

    g["fails"] = fails
    g["pass"] = not fails
    os.makedirs(os.path.dirname(os.path.abspath(outp)), exist_ok=True)
    with open(outp, "w") as f:
        json.dump(g, f, indent=1)
    print(f"[gate_score] O1 node values {tot['O1_node_values']}, compared {tot['compared_total']}, "
          f"mismatched {tot['mismatched_total']}, mutants {m['killed']}/{len(m['mutants'])}, "
          f"bench zero file I/O {io_ok} -> {'PASS' if g['pass'] else 'FAIL ' + str(fails)}")
    sys.exit(0 if g["pass"] else 1)


if __name__ == "__main__":
    main()
