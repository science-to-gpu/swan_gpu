#!/usr/bin/env python3
"""Summary / verdict of the lane-m1b-fixtures gate (scripts/gate_m1b_fixtures.sh) -> gate.json.  Exit 0 = PASS.

Every criterion is RE-DERIVED from the evidence files below the gate root under the CURRENT snapshot binding
(tests/m1b_fixtures/gate.py validate_case / validate_negatives); a missing, contradictory, failed, tampered or stale
evidence file fails its criterion with the reason (lane m1b-fixtures Pass 1 finding 3).  No `ok` flag written by an
earlier step or run is trusted.  Pass 2 finding 3: every parity / SRC census / audit report must name THIS case (parity
also this deck's deck_sha256), every parity mode carries a complete, consistent `files` map (every reference output of
this deck's manifest with its reference hash, all equal), and the audit / corrupt-stream negatives are EXACTLY the
pre-registered sets (gate.AUDIT_NEG_REQUIRED, corrupt_sp.REQUIRED_MODES).  --no-tamper skips criterion 9 (used by tamper.py for its nested summaries).
"""
import argparse, json, os, re, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "oracle", "tools"))
import gate as G  # noqa: E402
import caseman  # noqa: E402

PIN = "bbd80445984023a905c26d6f2c684ad087bd3afe2ff33cab4f0aeef397c7302f"
TAMPER = ("control", "delete-sbot-parity", "surf-src-fail", "census-below-minimum", "stale-binding", "flip-done-ok",
          "src-files-map-missing", "src-hotfile-unequal", "other-case-parity", "omitted-audit-negatives",   # + Pass 2 finding 3
          "unexpected-output", "missing-print", "src-exit-97", "unexpected-corrupt-negative",
          "corrupt-applicable-dropped")                                                         # + Pass 3 F3


def builds_valid(g, b):
    """builds.ok must hold the binding of THIS snapshot (commit, patches, decks, executables); every exe = fingerprint"""
    R = []
    bo = G.jload(os.path.join(g, "builds.ok"))
    if bo is None:
        R.append("builds.ok missing or unreadable")
    else:
        for k in ("commit", "patches", "decks", "exe_sha256"):
            if bo.get(k) != b.get(k):
                R.append(f"builds.ok {k} differs from the current snapshot")
    for v in G.VARIANTS:
        fp = caseman.fingerprint(v).get("exe_sha256")
        if not fp or fp != b["exe_sha256"].get(v):
            R.append(f"variant {v}: executable does not match its attested fingerprint")
    return R


def tamper_valid(g, bsha):
    t = G.jload(os.path.join(g, "done", "_tamper.json")) or {}
    R = [] if t.get("binding_sha") == bsha else ["tamper negatives missing or bound to another snapshot"]
    for k in TAMPER:
        s = (t.get("scenarios") or {}).get(k)
        if not s:
            R.append(f"tamper scenario {k} missing")
        elif not s.get("as_intended"):
            R.append(f"tamper scenario {k}: {s.get('why')}")
    return R, t


def main():
    ap = argparse.ArgumentParser()
    for k in ("root", "out", "commit", "dirty", "patch-clean", "disk-rc", "lane-mb", "wall"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--build-ok", default=None, help="ignored (builds are validated from builds.ok + fingerprints)")
    ap.add_argument("--no-tamper", action="store_true")
    a = ap.parse_args()
    g = a.root
    b = G.binding()
    bsha = b["sha"]
    crit = {}
    pin = caseman.pinned_exe() or PIN
    serial = b["exe_sha256"].get("serial")
    br = builds_valid(g, b)
    crit["1_serial_pin"] = {"serial_exe_sha256": serial, "pinned": pin, "variants": b["exe_sha256"], "commit": b["commit"],
                            "binding_sha": bsha, "reasons": br, "ok": serial == pin == PIN and not br}
    crit["2_patches_regenerated_identical"] = {"changed_files_after_mkpatch": int(a.patch_clean), "ok": a.patch_clean == "0"}
    cases = {}
    for c in G.NEW + G.REG:
        ok, why = G.validate_case(g, c, bsha, b)
        cases[c] = {"ok": ok, "reasons": why}
    for key, tag in (("3_parity", "parity"), ("4_subsource_census", "census"), ("5_quirk_canaries", "canary"),
                     ("6_access_audit", "audit")):
        rs = {c: [r for r in v["reasons"] if f" [{tag}] " in r or (tag == "parity" and " [record] " in r)]
              for c, v in cases.items()}
        crit[key] = {"reasons": {c: r for c, r in rs.items() if r}, "ok": not any(rs.values())}
    # witnesses (informational detail; the verdict above already re-derived them from the census / audit files)
    W = lambda c, k: ((G.jload(os.path.join(g, "census", f"{c}.json")) or {}).get("witnesses") or {}).get(k, 0)
    q2 = {c: W(c, "q2_stale_actot_read") for c in G.NEW + G.REG if W(c, "q2_stale_actot_read")}
    q3 = {c: W(c, "q3_out_of_sector_accumulated") for c in G.NEW + G.REG if W(c, "q3_out_of_sector_accumulated")}
    crit["5_quirk_canaries"].update({"q2_savepoint_witness": q2, "q3_savepoint_witness": q3})
    crit["5_quirk_canaries"]["ok"] = crit["5_quirk_canaries"]["ok"] and "m1b_wind_cap" in q2 and "m1b_spherical" in q3
    aud = {}
    for c in G.NEW:
        d = G.jload(os.path.join(g, "audit", f"{c}.json")) or {}
        un = d.get("unexplained")
        aud[c] = {"unexplained": len(un) if isinstance(un, list) else None, "quirk_hazards": d.get("quirk_hazards"),
                  "static_summary": d.get("static_summary"), "window": d.get("window_iterations")}
    crit["6_access_audit"]["cases"] = aud
    # source-cited static inventory (cross-solve / frozen state the window cannot locate) == the pristine source
    import static_inventory as SI
    try:
        r = SI.inventory()
        mods = {m: [f"{x['name']} {x['file']}:{x['line']}" for x in SI.module_saves(m)]
                for m in sorted({m for v in r.values() for m in v["uses"]})}
        old = json.load(open(SI.OUT))
        inv_ok = old["routines"] == json.loads(json.dumps(r)) and old["modules"] == mods
    except Exception as e:                        # unreadable / missing committed inventory
        inv_ok = False
    crit["6_access_audit"]["static_inventory_matches_source"] = inv_ok
    if not inv_ok:
        crit["6_access_audit"]["ok"] = False
        crit["6_access_audit"]["reasons"]["_static_inventory"] = ["tests/m1b_fixtures/static_inventory.json differs from the pristine source"]
    nok, nwhy = G.validate_negatives(g, bsha, b)
    crit["7_negatives"] = {"reasons": nwhy, "ok": nok}
    pk = G.jload(os.path.join(g, "done", "_peak.json")) or {}
    mpeak = pk.get("peak_scratch_mb")
    crit["8_hygiene"] = {"commit": a.commit, "dirty": a.dirty != "0", "dirty_files": int(a.dirty), "disk_check_rc": int(a.disk_rc),
                         "lane_data_mb_after": int(a.lane_mb), "gpu_commands": 0,
                         "measured_scratch_peak_mb": mpeak, "scratch_peak_limit_mb": 3072,
                         "commit_is_bound": a.commit == b["commit"],
                         "gpu_evidence": "CUDA_VISIBLE_DEVICES='' for every child; scripts/gpu_run.sh not invoked by the gate",
                         "ok": a.dirty == "0" and a.disk_rc == "0" and int(a.lane_mb) <= 100 and a.commit == b["commit"]
                               and mpeak is not None and mpeak <= 3072}
    if not a.no_tamper:
        tr, t = tamper_valid(g, bsha)
        crit["9_resume_tamper_negatives"] = {"reasons": tr, "scenarios": (t.get("scenarios") or {}), "ok": not tr}
    verdict = all(v["ok"] for v in crit.values())
    out = {"gate": "m1b-fixtures", "verdict": "PASS" if verdict else "FAIL", "commit": a.commit, "dirty": a.dirty != "0",
           "binding_sha": bsha, "wall_s": int(a.wall), "peak_scratch_mb": mpeak, "cases_new": G.NEW,
           "cases_regression": G.REG, "control_deck": G.CONTROL, "cases": cases, "criteria": crit,
           "failed": sorted(k for k, v in crit.items() if not v["ok"])}
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"[gate] m1b-fixtures {out['verdict']} commit={a.commit[:10]} dirty={out['dirty']} wall={a.wall}s "
          f"failed={out['failed']} peak_scratch={mpeak} MB lane_data={a.lane_mb} MB -> {a.out}")
    for c, v in cases.items():
        for r in v["reasons"][:3]:
            print("   ", r)
    for r in nwhy[:4]:
        print("   ", r)
    return 0 if verdict else 1


if __name__ == "__main__":
    sys.exit(main())
