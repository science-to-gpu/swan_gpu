#!/usr/bin/env python3
"""Python tests of swg_batch.BatchEngine (lane m2-inverse-engine; run by scripts/gate_m2_inverse.sh).

  test_engine.py <work> <out.json> [--cuda]

<work> is the gate work directory (cap/v00.0001.swgc, oracle/<case>.{bot,mat,json}). Libraries: $SWG_BATCH_LIB and
$SWG_ROI_LIB (cpu-asan or cuda builds). Tests (each one JSON record, failures listed):
  E1 oracle     update_bathymetry (v01: rewetting shoreline) + cold solve + zero-copy extract == SWAN BLOCK .mat bitwise
                (12 quantities, OVEXCV exactly at SWAN's exception cells); warm init receipt icond 4
  E2 lifetime   close() / with: every later call raises ValueError; views and RoiPlan outputs outlive the engine
                (native kept while a view lives, freed with the last view); no leak of native engines
  E3 refusals   out-of-range / duplicate slots, foreign / closed plan, unsolved slot, refused update publishes nothing,
                device BOTLEV on cpu, stream 0, bad layout sizes
  E4 tiling     auto_capacity: bytes(cap) <= budget < bytes(cap + 1); an engine at that capacity has exactly that arena
  E6 r1         Block-3 Pass-1 Class A fail-first regressions (both backends):
                #1 cold_verify of a custom-boundary (set_boundary) warm finalist == a true same-boundary cold solve
                   (0 AC2 words, 0 HS values); #2 update_bathymetry(g, botlev=None, gamma=..) keeps group g's CURRENT
                   BOTLEV (== passing the perturbed BOTLEV + gamma together, 0 AC2 words); #3 lifecycle:
                   solve -> set_boundary -> init warm -> solve succeeds (== RESET_FROM with the same boundary, bitwise),
                   solve -> solve / assign -> solve / update -> solve / set_boundary -> solve without init: E_STATE;
                   polish: swg_batch_info reports the base deck parameters after a group update, RHO / DNORTH from
                   the capsule, fence(None / 0) and a host botlev with a stream refused
  E5 streams    (cuda) extraction on a non-blocking stream followed at once by init + solve on the engine: the extracted
                values equal a fully synchronised reference (engine waits for the reader), 4 trials; views exported
                with __dlpack__(stream=s)
"""
import gc, json, os, sys, traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "python"))
sys.path.insert(0, HERE)

import swg_batch as sb  # noqa: E402
from swg_batch import engine as E  # noqa: E402
from swg_batch.dlpack import from_dlpack  # noqa: E402
import gate_m2 as G  # noqa: E402

ALLQ = ["HS", "TM01", "RTP", "TPS", "DIR", "DSPR", "QB", "DISSURF", "UBOT", "PDIR", "DEP", "URMS"]


class T:
    def __init__(self):
        self.recs, self.cur = [], None

    def start(self, name):
        self.cur = dict(test=name, checks=0, failed=[])
        self.recs.append(self.cur)

    def ok(self, cond, what):
        self.cur["checks"] += 1
        if not cond:
            self.cur["failed"].append(what)
            print("[test_engine] FAIL %s: %s" % (self.cur["test"], what), flush=True)

    def raises(self, exc, fn, what, status=None):
        try:
            fn()
        except exc as e:  # noqa: BLE001
            self.ok(status is None or getattr(e, "status", None) == status, "%s: status %s != %s" % (what, getattr(e, "status", None), status))
            return e
        except Exception as e:  # noqa: BLE001
            self.ok(False, "%s: raised %s %s, expected %s" % (what, type(e).__name__, e, exc.__name__))
            return None
        self.ok(False, "%s: no exception" % what)
        return None


def bot(work, case):
    return np.array(open(os.path.join(work, "oracle", case + ".bot")).read().split(), dtype=np.float32)


def params(case):
    v = G.variants()[G.cases()[case]["var"]]
    return dict(wlev=v["wlev"], alpha=v["alpha"], gamma=v["gamma"], cfjon=v["cfjon"])


def mat_cmp(vals, work, case, quantities):
    """vals [nodes][nq] float32 vs SWAN's .mat (raw bits; OVEXCV <-> NaN pattern) -> mismatching values"""
    m = G.load_mat5(os.path.join(work, "oracle", case + ".mat"))
    v = np.ascontiguousarray(vals, np.float32).view(np.uint32)
    bad = 0
    for i, q in enumerate(quantities):
        e = m[G.QNAMES[sb.QTY[q]]].reshape(-1)
        ov = np.float32(sb.OVEXCV[q]).view(np.uint32)
        exc = e == G.SENTINEL
        ok = np.where(exc, v[:, i] == ov, (v[:, i] == e) & (v[:, i] != ov))
        bad += int(np.sum(~ok))
    return bad


def e1_oracle(t, work, cap, backend):
    t.start("E1_oracle_%s" % backend)
    nodes = np.arange(G.MXC * G.MYC, dtype=np.int32)
    with E.BatchEngine(cap, capacity=2, groups=2, backend=backend) as eng:
        rep = eng.update_bathymetry(1, bot(work, "v01"), **params("v01"))
        t.ok(rep["accepted"] == 1 and rep["wet"] > 0, "update accepted")
        eng.assign([0, 1], [0, 1])
        eng.init([0, 1], "cold")
        rc = eng.solve([0, 1])
        o0, o1 = G.load_strict(os.path.join(work, "oracle", "v00.json")), G.load_strict(os.path.join(work, "oracle", "v01.json"))
        t.ok(rc[0]["iterations"] == o0["iterations"] and rc[1]["iterations"] == o1["iterations"], "iterations == oracle")
        t.ok(all(r["icond"] == 0 and r["status"] in (0, 1) and r["stopc_kind"] == 1 for r in rc), "cold receipts")
        plan = eng.roi_plan(nodes, ALLQ)
        s = sb.Stream() if backend == "cuda" else None
        eng.extract(plan, [0, 1], stream=s)
        out = plan.download(stream=s)
        t.ok(mat_cmp(out["values"][0], work, "v00", ALLQ) == 0, "slot 0 (base) == SWAN .mat bitwise")
        t.ok(mat_cmp(out["values"][1], work, "v01", ALLQ) == 0, "slot 1 (v01 rewetting) == SWAN .mat bitwise")
        t.ok(int(out["wet_mask"][1].sum()) > int(out["wet_mask"][0].sum()), "v01 wets more ROI nodes than the base")
        eng.init([1], "warm")
        rw = eng.solve([1])[0]
        t.ok(rw["icond"] == 4 and rw["init_mode"] == 1 and rw["status"] in (0, 1) and rw["mxitst"] == rc[1]["mxitst"], "warm receipt icond 4")
        plan.close()
        if s:
            s.close()
    gc.collect()
    t.ok(E.native_live() == 0, "no native engine left")


def e2_lifetime(t, work, cap, backend):
    t.start("E2_lifetime_%s" % backend)
    gc.collect()
    n0, p0 = E.native_live(), sb.native_live()["plan"]
    eng = E.BatchEngine(cap, capacity=1, groups=1, backend=backend)
    eng.assign([0], [0])
    eng.init([0], "cold")
    eng.solve([0])
    ref = eng.download(0)
    views = eng.views()
    plan = eng.roi_plan(np.arange(10, dtype=np.int32), ["HS", "DEP"])
    eng.extract(plan, [0])
    outs = plan.outputs(1)
    eng.close()
    for name, fn in [("solve", lambda: eng.solve([0])), ("init", lambda: eng.init([0])), ("download", lambda: eng.download(0)),
                     ("views", lambda: eng.views()), ("roi_plan", lambda: eng.roi_plan([0], ["HS"])),
                     ("extract", lambda: eng.extract(plan, [0])), ("update", lambda: eng.update_bathymetry(0)),
                     ("assign", lambda: eng.assign([0], [0])), ("synchronize", lambda: eng.synchronize())]:
        t.raises(ValueError, fn, "closed engine: " + name)
    t.ok(E.native_live() == n0 + 1, "native engine kept while views live")
    if backend == "cpu":
        a = np.from_dlpack(views["ac2"])
        t.ok(np.array_equal(a[0].view(np.uint32), ref.view(np.uint32)), "view outlives close(): AC2 == download")
        del a
    else:
        b = from_dlpack(views["ac2"], stream=1)
        t.ok(b.ptr == views["ac2"].ptr and b.shape == views["ac2"].shape, "cuda view outlives close(): DLPack import ok")
        del b
    del views
    gc.collect()
    if backend == "cuda":  # the plan retains its in-flight extraction state (and with it the engine) until it syncs
        t.ok(E.native_live() == n0 + 1, "in-flight extraction keeps the native engine alive")
        plan.synchronize()
        gc.collect()
    t.ok(E.native_live() == n0, "native engine freed with the last view / extraction")
    plan.close()
    del outs, plan
    gc.collect()
    t.ok(sb.native_live()["plan"] == p0, "plan freed")
    # with-block: a view escaping the block keeps the native alive
    with E.BatchEngine(cap, capacity=1, groups=1, backend=backend) as e2:
        e2.assign([0], [0])
        e2.init([0], "cold")
        e2.solve([0])
        v = e2.views()["columns"]
        e_mcgrd = e2.mcgrd
    t.ok(e2.closed and E.native_live() == n0 + 1, "with: view keeps the native alive")
    if backend == "cpu":
        d = np.from_dlpack(v)
        t.ok(d.shape == (1, 4, e_mcgrd) and np.isfinite(d).all() and (d[0, 0] > 0).any(), "with: view readable after exit (DEP2 row)")
        del d
    del v, e2
    gc.collect()
    t.ok(E.native_live() == n0, "with: freed with the view")


def e3_refusals(t, work, cap, backend):
    t.start("E3_refusals_%s" % backend)
    with E.BatchEngine(cap, capacity=3, groups=2, backend=backend) as eng:
        t.raises(IndexError, lambda: eng.assign([3], [0]), "slot out of range")
        t.raises(IndexError, lambda: eng.assign([-1], [0]), "negative slot")
        t.raises(IndexError, lambda: eng.assign([0], [2]), "group out of range")
        t.raises(ValueError, lambda: eng.init([0, 0], "cold"), "duplicate slots")
        t.raises(ValueError, lambda: eng.solve([]), "empty slots")
        t.raises(E.SwgBatchError, lambda: eng.solve([0]), "solve without init", E.E_STATE)
        t.raises(E.SwgBatchError, lambda: eng.init([1], "warm"), "warm without state", E.E_STATE)
        t.raises(IndexError, lambda: eng.init([0], "reset", src=[7]), "reset src out of range")
        t.raises(ValueError, lambda: eng.update_bathymetry(0, np.zeros(5, np.float32)), "botlev size")
        t.raises(IndexError, lambda: eng.update_bathymetry(2), "update group out of range")
        if backend == "cpu":
            t.raises(ValueError, lambda: eng.update_bathymetry(0, 12345), "device botlev on cpu")
        b = bot(work, "v00").copy()
        b[100] = np.nan
        e = t.raises(E.SwgBatchError, lambda: eng.update_bathymetry(1, b), "non-finite botlev refused", E.E_REFUSED)
        t.ok(e is not None and e.report is not None and e.report["refused_counts"]["nonfinite"] > 0, "refusal report names the arm")
        dry = np.full(G.MXC * G.MYC, -5.0, np.float32)
        t.raises(E.SwgBatchError, lambda: eng.update_bathymetry(1, dry), "all-dry botlev refused", E.E_REFUSED)
        eng.assign([0, 1, 2], [0, 1, 0])
        eng.init([0, 1, 2], "cold")
        rc = eng.solve([0, 1])
        a0, a1 = eng.download(0), eng.download(1)
        t.ok(np.array_equal(a0.view(np.uint32), a1.view(np.uint32)) and rc[0]["iterations"] == rc[1]["iterations"],
             "refused updates published nothing (group 1 still == base)")
        plan = eng.roi_plan(np.arange(20, dtype=np.int32), ["HS"])
        t.raises(E.SwgBatchError, lambda: eng.extract(plan, [2]), "extract of an unsolved slot", E.E_STATE)
        t.raises(IndexError, lambda: eng.extract(plan, [5]), "extract slot out of range")
        foreign = sb.RoiPlan(eng.grid, eng._params, np.arange(20, dtype=np.int32), ["HS"], eng.capacity, backend=backend)
        t.raises(ValueError, lambda: eng.extract(foreign, [0]), "foreign plan refused")
        foreign.close()
        with E.BatchEngine(cap, capacity=3, groups=1, backend=backend) as other:
            p2 = other.roi_plan(np.arange(20, dtype=np.int32), ["HS"])
            t.raises(ValueError, lambda: eng.extract(p2, [0]), "plan of another engine refused")
            p2.close()
        eng.update_bathymetry(0, gamma=0.7)
        t.raises(E.SwgBatchError, lambda: eng.extract(plan, [0]), "group update makes its slots unsolved", E.E_STATE)
        if backend == "cuda":
            t.raises(ValueError, lambda: eng.extract(plan, [1], stream=0), "stream 0 refused")
            v = eng.views()["ac2"]
            t.raises(BufferError, lambda: v.__dlpack__(stream=0), "views: __dlpack__(stream=0) refused")
            del v
        plan.close()
        t.raises(ValueError, lambda: eng.extract(plan, [1]), "closed plan refused")
    gc.collect()


def e4_tiling(t, work, cap, backend):
    t.start("E4_tiling_%s" % backend)
    b1, b2, b8 = (E.plan_bytes(cap, n, n, backend) for n in (1, 2, 8))
    t.ok(0 < b1 < b2 < b8, "plan bytes increase with capacity")
    budget = b8 + (b8 - E.plan_bytes(cap, 7, 7, backend)) // 2
    r = E.auto_capacity(cap, budget, 100, backend)
    t.ok(r["capacity"] == 8 and r["bytes"] <= budget < E.plan_bytes(cap, 9, 9, backend), "auto_capacity: largest fitting B (%s)" % r)
    t.ok(r["ntiles"] == 13 and r["tiles"][-1] == (96, 100), "tiles cover all variants")
    t.raises(E.SwgBatchError, lambda: E.auto_capacity(cap, b1 - 1, 4, backend), "budget below one case", E.E_VRAM)
    with E.BatchEngine(cap, capacity=8, groups=8, backend=backend, budget_bytes=budget) as eng:
        t.ok(eng.info["arena_bytes"] == b8, "engine arena == plan_bytes (%d vs %d)" % (eng.info["arena_bytes"], b8))
    t.raises(E.SwgBatchError, lambda: E.BatchEngine(cap, capacity=9, groups=9, backend=backend, budget_bytes=budget),
             "capacity over budget refused", E.E_VRAM)
    gc.collect()


def _bits(a):
    return np.ascontiguousarray(a).view(np.uint32)


def e6_r1(t, work, cap, backend):
    t.start("E6_r1_%s" % backend)
    nodes = np.arange(G.MXC * G.MYC, dtype=np.int32)
    with E.BatchEngine(cap, capacity=4, groups=2, backend=backend) as eng:
        bd = eng.boundary()
        t.ok(bd["spectra"].shape == (eng.nbnd, eng.mdc * eng.msc) and float(bd["spectra"].max()) > 0, "boundary(): deck rows")
        # a custom boundary: the deck's spectra scaled and rolled one direction bin (non-negative, finite)
        sp = bd["spectra"].reshape(eng.nbnd, eng.msc, eng.mdc)
        custom = (np.roll(sp, 1, axis=2) * np.float32(1.35)).reshape(eng.nbnd, -1).astype(np.float32)
        custom2 = (sp * np.float32(0.8)).reshape(eng.nbnd, -1).astype(np.float32)
        eng.assign([0, 1, 2, 3], [0, 0, 0, 0])
        # ---- #1 cold_verify keeps the finalist's applied boundary
        eng.set_boundary(1, custom, bd["xp"], bd["yp"])
        eng.set_boundary(3, custom, bd["xp"], bd["yp"])
        eng.init([0, 1, 3], "cold")
        eng.solve([0, 1, 3])          # 0: deck boundary cold, 1: seed, 3: true same-boundary cold reference
        ref3, ref0 = eng.download(3), eng.download(0)
        t.ok(not np.array_equal(_bits(ref3), _bits(ref0)), "custom boundary changes the cold solve (test is sensitive)")
        eng.init([1], "warm")
        eng.solve([1])                # warm finalist
        plan = eng.roi_plan(nodes, ["HS"])
        cv = eng.cold_verify(plan, [1], [2])
        a2 = eng.download(2)
        t.ok(np.array_equal(_bits(a2), _bits(ref3)), "#1 cold_verify AC2 == same-boundary cold solve (%d words differ)"
             % int(np.sum(_bits(a2) != _bits(ref3))))
        eng.extract(plan, [3])
        h3 = plan.download()["values"][0]
        t.ok(np.array_equal(_bits(cv["cold"][0]), _bits(h3)), "#1 cold_verify HS == same-boundary cold HS bitwise")
        t.ok(cv["receipts_cold"][0]["icond"] == 0, "#1 cold receipt icond 0")
        # copy of a boundary that was changed after the source's last init is refused (applied spectra not held)
        eng.set_boundary(1, custom2, bd["xp"], bd["yp"])
        t.raises(E.SwgBatchError, lambda: eng.copy_boundary(2, 1), "#1 copy of a pending boundary refused", E.E_STATE)
        t.raises(E.SwgBatchError, lambda: eng.cold_verify(plan, [1], [2]), "#1 cold_verify of a slot with a pending boundary refused")
        # ---- #3a solve -> set_boundary -> init warm -> solve (== RESET_FROM of the same state with the same boundary)
        eng.set_boundary(0, custom2, bd["xp"], bd["yp"])
        t.raises(E.SwgBatchError, lambda: eng.solve([1]), "#3 set_boundary -> solve without init", E.E_STATE)
        eng.init([0], "reset", src=[1])
        eng.init([1], "warm")
        r01 = eng.solve([0, 1])
        t.ok(r01[1]["icond"] == 4 and r01[1]["init_mode"] == 1 and r01[0]["iterations"] == r01[1]["iterations"],
             "#3a warm after set_boundary: receipt icond 4, iterations == reset reference")
        t.ok(np.array_equal(_bits(eng.download(0)), _bits(eng.download(1))), "#3a warm after set_boundary == reset reference bitwise")
        # ---- #3b-d no solve without an explicit init
        t.raises(E.SwgBatchError, lambda: eng.solve([1]), "#3b solve -> solve without init", E.E_STATE)
        eng.assign([1], [0])
        t.raises(E.SwgBatchError, lambda: eng.solve([1]), "#3c solve -> assign (same group) -> solve without init", E.E_STATE)
        eng.init([1], "warm")
        eng.assign([1], [1])
        t.raises(E.SwgBatchError, lambda: eng.solve([1]), "#3c init -> assign (new group) -> solve without init", E.E_STATE)
        eng.init([1], "cold")
        eng.update_bathymetry(1, gamma=0.7)
        t.raises(E.SwgBatchError, lambda: eng.solve([1]), "#3d init -> update_group -> solve without init", E.E_STATE)
        eng.init([1], "cold")
        eng.solve([1])
        eng.update_bathymetry(1, gamma=0.73)
        t.raises(E.SwgBatchError, lambda: eng.solve([1]), "#3d solve -> update_group -> solve without init", E.E_STATE)
        eng.init([1], "warm")
        t.ok(eng.solve([1])[0]["icond"] == 4, "#3d warm continuation after a group update")
        plan.close()
    with E.BatchEngine(cap, capacity=2, groups=2, backend=backend) as eng:
        # ---- #2 parameter-only update keeps the group's current BOTLEV
        p3 = params("v03")
        eng.update_bathymetry(1, bot(work, "v03"), **p3)
        eng.update_bathymetry(1, gamma=0.6)                 # botlev=None: keep v03
        eng.update_bathymetry(0, bot(work, "v03"), **dict(p3, gamma=0.6))
        eng.assign([0, 1], [0, 1])
        eng.init([0, 1], "cold")
        rc = eng.solve([0, 1])
        a0, a1 = eng.download(0), eng.download(1)
        t.ok(np.array_equal(_bits(a0), _bits(a1)) and rc[0]["iterations"] == rc[1]["iterations"],
             "#2 botlev=None keeps the group's BOTLEV (%d AC2 words differ)" % int(np.sum(_bits(a0) != _bits(a1))))
        # polish: info = the base deck's parameters, not group 0's current ones
        i = E.Info()
        E._check(E.lib().swg_batch_info(eng._h(), E.C.byref(i)), "info")
        t.ok(abs(i.psurf2 - eng.info["psurf2"]) == 0 and i.psurf2 != np.float32(0.6), "info: base gamma after a group update")
        t.ok(eng._params["rho"] == np.float32(1025.0) and eng._params["dnorth"] == np.float32(90.0), "grid: RHO / DNORTH of the deck")
        t.raises(ValueError, lambda: eng.fence(None), "fence(None) refused")
        t.raises(ValueError, lambda: eng.fence(0), "fence(0) refused")
        t.raises(ValueError, lambda: eng.update_bathymetry(0, bot(work, "v00"), stream=0), "host botlev with stream 0 refused")
    gc.collect()
    t.ok(E.native_live() == 0, "no native engine left")


def e5_streams(t, work, cap):
    t.start("E5_streams_cuda")
    nodes = np.arange(G.MXC * G.MYC, dtype=np.int32)
    with E.BatchEngine(cap, capacity=2, groups=2, backend="cuda") as eng:
        eng.update_bathymetry(1, bot(work, "v03"), **params("v03"))
        eng.assign([0, 1], [0, 1])
        eng.init([0, 1], "cold")
        eng.solve([0, 1])
        plan = eng.roi_plan(nodes, ALLQ)
        eng.extract(plan, [0, 1])
        ref = plan.download()["values"].copy()
        s1, s2 = sb.Stream(), sb.Stream()
        for trial in range(4):
            eng.extract(plan, [0, 1], stream=s1)
            # the engine overwrites both slots at once (no host sync): it must wait for the reader on s1
            eng.init([0, 1], "cold")
            eng.solve([0, 1])
            got = plan.download(stream=s2)["values"]
            t.ok(np.array_equal(got.view(np.uint32), ref.view(np.uint32)), "trial %d: extraction before overwrite == reference" % trial)
        t.ok(mat_cmp(ref[1], work, "v03", ALLQ) == 0, "reference == SWAN .mat (v03 island)")
        v = eng.views()["ac2"]
        b = from_dlpack(v, stream=s2.handle)
        t.ok(b.ptr == v.ptr, "views exported on a foreign stream")
        del b, v
        plan.close()
        s1.close()
        s2.close()
    gc.collect()
    t.ok(E.native_live() == 0, "no native engine left")


def main():
    a = sys.argv[1:]
    if len(a) < 2:
        sys.exit(__doc__)
    work, outp, cuda = a[0], a[1], "--cuda" in a
    cap = os.path.join(work, "cap", "v00.0001.swgc")
    t = T()
    backends = ["cpu"] + (["cuda"] if cuda else [])
    for be in backends:
        for fn in (e1_oracle, e2_lifetime, e3_refusals, e4_tiling, e6_r1):
            try:
                fn(t, work, cap, be)
            except Exception:  # noqa: BLE001
                t.ok(False, "exception: " + traceback.format_exc(limit=4))
    if cuda:
        try:
            e5_streams(t, work, cap)
        except Exception:  # noqa: BLE001
            t.ok(False, "exception: " + traceback.format_exc(limit=4))
    res = dict(tests=t.recs, ntests=len(t.recs), checks=sum(r["checks"] for r in t.recs),
               failed=sum(len(r["failed"]) for r in t.recs), cuda=cuda, batch_lib=E.lib().path, roi_lib=sb.lib().path)
    res["pass"] = res["failed"] == 0 and res["ntests"] == 5 * len(backends) + (1 if cuda else 0)
    G.dump(outp, res)
    print("[test_engine] %s: %d tests, %d checks, %d failed" % ("PASS" if res["pass"] else "FAIL", res["ntests"], res["checks"], res["failed"]))
    sys.exit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
