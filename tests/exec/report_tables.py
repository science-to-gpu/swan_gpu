#!/usr/bin/env python3
"""Markdown tables of docs/measurements/M1A_EXEC.md from a gate run of lane m1a-exec.
Usage: report_tables.py <gate out dir>   (reads gate.json and timing/*.json; prints to stdout)"""
import json
import os
import sys

out = sys.argv[1]
g = json.load(open(os.path.join(out, "gate.json")))
d = g["numbers"].get("decision")
PROF = ["light", "mixed", "heavy"]


def series(prof, B):
    return json.load(open(os.path.join(out, "timing", "bench_haringvliet_%s_B%d.json" % (prof, B))))


print("gate: commit %s dirty %s pass %s checks %d/%d mutants %d/%d (%s .. %s), host %s, resumed %d times\n" % (
    g["commit"][:12], g["dirty_tree"], g["pass"], g["checks_passed"], g["checks_total"], g["mutants_killed"], g["mutants_total"], g["started_utc"], g["finished_utc"],
    g.get("host", {}), g.get("resumed_runs", 0)))
print("### schedule and DAG\n")
for name in ("haringvliet_dag", "general_random_dag", "general_mesh_dag"):
    print("| %s sweep | tasks | levels | max width | DAG edges (RAW/WAR/WAW) | roots | critical path | max in/out | fixed form |" % name.replace("_dag", ""))
    print("|---|---|---|---|---|---|---|---|---|")
    for i, s in enumerate(g["numbers"][name]):
        print("| %d | %d | %d | %d | %d (%d/%d/%d) | %d | %d | %d/%d | %s |" % (i + 1, s["tasks"], s["levels"], s["max_width"], s["dag_edges"], s["raw"], s["war"], s["waw"],
                                                                             s["dag_roots"], s["dag_critical_path"], s["dag_max_indeg"], s["dag_max_outdeg"],
                                                                             "yes" if s["dag_fixed_form"] else "no"))
    print()
if not d:
    sys.exit(0)
print("### series labels\n")
print("| series | GPU idle | utilisation samples % | attempts | host load average before → after (1 min) |")
print("|---|---|---|---|---|")
for t, v in sorted(g["numbers"]["timing_series"].items()):
    la = [x.split()[0] if x else "?" for x in (v.get("host_loadavg") or ["", ""])]
    print("| %s | %s | %s | %d | %s → %s |" % (t, "yes" if v["idle"] else "NO", v["utilization_samples_percent"], v["attempts"], la[0], la[1]))
print()
oc = g["numbers"].get("ordering_cost")
if oc:
    bins = sorted(next(iter(oc["per_executor"].values()))["us_per_level"], key=lambda k: int(k.split("_")[0]))
    print("### 4-bin populated chain wall time on this card: chain of one-task levels, µs per level (median [min, max] of the rounds)\n")
    print("| variant | host launches / iteration (chain, %d levels) | " % next(iter(oc["per_executor"].values()))["chain_levels_per_iteration"] + " | ".join(b.replace("_", " ") for b in bins) + " |")
    print("|---|---|" + "---|" * len(bins))
    for v, e in oc["per_executor"].items():
        print("| %s | %d | " % (v.replace("cuda:", ""), e["launches_per_iteration_chain"]) +
              " | ".join("%.2f [%.2f, %.2f]" % (e["us_per_level"][b]["median"], e["us_per_level"][b]["min"], e["us_per_level"][b]["max"]) for b in bins) + " |")
    f = oc["levels_with_forced_host_sync_us_per_level"]
    print("| levels + forced host sync per level (profile run) | one per level | " + " | ".join("%.2f (min %.2f)" % (f[b]["median"], f[b]["min"]) for b in bins) + " |")
    print()
    h = oc["haringvliet"]
    print("### Haringvliet (%d levels per iteration), M0 probe, B=1: host launches per iteration and wall per level\n" % h["levels_per_iteration"])
    print("| variant | host launches / iteration | µs per level |")
    print("|---|---|---|")
    for v in h["launches_per_iteration"]:
        print("| %s | %d | %.2f |" % (v.replace("cuda:", ""), h["launches_per_iteration"][v], h["light_B1_us_per_level"][v]))
    print()
variants = [v["variant"] for v in series("light", 1)["variants"]]
print("### steady wall per iteration, ms (median of %d paired rounds)\n" % series("light", 1)["rounds"])
print("| variant | " + " | ".join("%s B=%d" % (p, B) for p in PROF for B in (1, 8)) + " | launches/it |")
print("|---|" + "---|" * 7)
for v in variants:
    print("| %s | " % v.replace("cuda:", "") + " | ".join("%.2f" % d["absolute_ms_per_iteration"][p]["B%d" % B][v] for p in PROF for B in (1, 8)) +
          " | %d |" % d["launches_per_iteration"][v])
print()
print("### paired ratio to launch-per-level (setup charged over 18 iterations), median [95 % interval]\n")
print("| variant | " + " | ".join("%s B=%d" % (p, B) for p in PROF for B in (1, 8)) + " |")
print("|---|" + "---|" * 6)
for v in variants[1:]:
    cells = []
    for p in PROF:
        for B in ("B1", "B8"):
            x = d["all_vs_levels"][v][p][B]
            cells.append("%.3f [%.3f, %.3f]" % (x["ratio"], x["lo"], x["hi"]))
    print("| %s | " % v.replace("cuda:", "") + " | ".join(cells) + " |")
print()
for dim in ("EXEC", "MAPPING", "LAYOUT"):
    x = d[dim]
    print("### rule on the probe series, %s — reference %s → rule verdict **%s** (provisional, nothing promoted)\n" % (dim, x["reference"], x["rule_verdict_on_probe"]))
    print("| candidate | " + " | ".join("%s B=1 | %s B=8 | passes" % (p, p) for p in PROF) + " | every profile |")
    print("|---|" + "---|" * 10)
    for k, c in x["candidates"].items():
        cells = []
        for p in PROF:
            t = c["profiles"][p]
            cells += ["%.3f [%.3f, %.3f]" % (t[B]["ratio"], t[B]["lo"], t[B]["hi"]) for B in ("B1", "B8")] + ["yes" if t["passes"] else "no"]
        print("| %s | " % k + " | ".join(cells) + " | %s |" % ("**yes**" if c["passes_every_profile"] else "no"))
    print()
    print("fully charged (backend create + first-iteration excess of both sides over 18 iterations), median [95 % interval]:\n")
    print("| candidate | " + " | ".join("%s B=%d" % (p, B) for p in PROF for B in (1, 8)) + " |")
    print("|---|" + "---|" * 6)
    for k, c in x["candidates"].items():
        cells = ["%.3f [%.3f, %.3f]" % (c["profiles"][p]["fully_charged"][B]["ratio"], c["profiles"][p]["fully_charged"][B]["lo"], c["profiles"][p]["fully_charged"][B]["hi"])
                 for p in PROF for B in ("B1", "B8")]
        print("| %s | " % k + " | ".join(cells) + " |")
    print()
print("### one-time cost per solve (backend create + first-iteration excess), ms\n")
print("| variant | " + " | ".join("%s B=%d" % (p, B) for p in PROF for B in (1, 8)) + " |")
print("|---|" + "---|" * 6)
for v in variants:
    print("| %s | " % v.replace("cuda:", "") + " | ".join("%.1f" % d["one_time_cost_ms"][p]["B%d" % B][v] for p in PROF for B in (1, 8)) + " |")
print()
print("### graph executor: creation and break-even\n")
print("| series | nodes | build ms | first iteration ms | device MiB outside the arena | gain ms/iteration | break-even iterations |")
print("|---|---|---|---|---|---|---|")
for k, v in d["graph_break_even"].items():
    print("| %s | %d | %.2f | %.2f | %.1f | %.3f | %s |" % (k, v["nodes"], v["graph_build_ms"], v["first_iteration_ms"], v["graph_device_bytes_outside_arena"] / 2 ** 20,
                                                       v["gain_ms_per_iteration"], v["break_even_iterations"]))
print()
print("### executor census (mixed profile)\n")
print("| variant | B | workers | blocks | residency | smem B/block | slots | arena MiB | atomics/task | empty polls/task | first sweep ms | create ms | transposes |")
print("|---|" + "---|" * 12)
for B in (1, 8):
    for v in series("mixed", B)["variants"]:
        b, q = v["backend"], v["backend"]["queue"]
        n = max(q["tasks"], 1)
        print("| %s | %d | %d | %d | %d | %d | %d | %.1f | %s | %s | %.2f | %.2f | %d |" % (
            v["variant"].replace("cuda:", ""), B, b["workers"], b["blocks"], b["residency_blocks"], b["smem_bytes"], b["slots"], b["arena_bytes"] / 2 ** 20,
            "%.1f" % (q["atomics"] / n) if q["tasks"] else "–", "%.1f" % (q["empty_polls"] / n) if q["tasks"] else "–",
            1e3 * v["first_use"]["first_sweep_s"], 1e3 * v["first_use"]["create_s"], b["transposes"]))
print()
print("### batch order (mixed profile, B=8), ms per iteration\n")
bo = d["batch_order"]
if bo:
    keys = list(bo)
    print("| variant | ids 0..7 | " + " | ".join(keys) + " |")
    print("|---|---|" + "---|" * len(keys))
    for v in variants:
        print("| %s | %.2f | " % (v.replace("cuda:", ""), d["absolute_ms_per_iteration"]["mixed"]["B8"][v]) + " | ".join("%.2f" % bo[k][v] for k in keys) + " |")
