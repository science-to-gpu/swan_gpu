#!/usr/bin/env python3
"""Python front end tests (python/swg_batch) for the ROI extractor (lane m2-roi-extract).

  test_python.py <fixture_dir> <out.json> [--cuda] [--synthetic-only]

P1 library + ABI + struct layout          P2 cpu RoiPlan == SWAN serial output (bitwise, via the Python path)
P3 DLPack on the host: numpy consumes plan outputs zero-copy (versioned capsule), swg_batch consumes numpy
   (legacy capsule), a numpy state passed through DLPack gives identical results
P4 cuda: DeviceArray state, DLPack-imported device state, plan outputs exported as kDLCUDA capsules == download,
   cuda == cpu bitwise
P5 tiler: Tenerife profiles at 11 / 32 GiB; on the device: plan against the real free VRAM, allocate the planned
   tile for TNF-MEDA-10 for real and run one extraction over it (zero OOM)
P6 guards: rotation / OBSTACLE / SETUP / currents refused; receipt; nestbnd; PBOT/cf; unsupported plan options
P7 lifetime + bounds (cpu, Block-2 review Class A): outputs(n > capacity) / negative refused; state extents, dtypes,
   devices and foreign-plan states refused; every call on a closed plan refused; a NumPy view, a Buffer and an
   unconsumed DLPack capsule outliving `with RoiPlan(...)` stay valid, and the native plan is destroyed exactly when
   the last of them is dropped
P8 cuda streams + lifetime (Block-2 review Class A): extraction on stream A read back on stream B through
   `__dlpack__(stream=B)` and through `from_dlpack(.., stream=B)` (async D2H on B) == cpu; two-stream back-to-back
   extractions with different active lists / states == cpu; stream 0 refused for CUDA, non-None refused for host;
   a state's temporary DLPack views and a freed DeviceArray stay alive until the extraction is known complete; a
   live capsule outliving the closed CUDA plan reads the right data and frees the plan when dropped; freed
   DeviceArray refused (state, export, to_host)
"""
import ctypes as C
import gc
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
import swg_batch as sb  # noqa: E402
from swg_batch import _capi as A  # noqa: E402
from swg_batch.dlpack import from_dlpack, kDLCPU, kDLCUDA  # noqa: E402

RESULTS = {}
SENT = 0x7F800001


def record(name, ok, **info):
    RESULTS[name] = {"pass": bool(ok), **info}
    print(f"[test_python] {name:34s} {'PASS' if ok else 'FAIL'} {json.dumps(info)[:160]}")


def load_bundle(d):
    meta = {"fp": {}, "ip": {}, "qty": [], "states": []}
    for line in open(os.path.join(d, "meta.txt")):
        t = line.split()
        if t[0] == "dims":
            meta["dims"] = list(map(int, t[1:]))
        elif t[0] == "fparam":
            meta["fp"][t[1]] = float(np.array([int(t[2], 16)], np.uint32).view(np.float32)[0])
        elif t[0] == "iparam":
            meta["ip"][t[1]] = int(t[2])
        elif t[0] == "qty":
            meta["qty"].append((t[1], t[3]))
        elif t[0] == "state":
            meta["states"].append((int(t[1]), t[2], t[3]))
    mxc, myc, mcgrd, mdc, msc = meta["dims"]
    grid = {"mxc": mxc, "myc": myc, "mcgrd": mcgrd, "mdc": mdc, "msc": msc,
            "kgrpnt": np.fromfile(os.path.join(d, "kgrpnt.i4"), "<i4"),
            "spcsig": np.fromfile(os.path.join(d, "spcsig.f4"), "<f4"),
            "spcdir": np.fromfile(os.path.join(d, "spcdir.f4"), "<f4")}
    fp, ip = meta["fp"], meta["ip"]
    params = {"ddir": fp["DDIR"], "frintf": fp["FRINTF"], "pi": fp["PI"], "grav": fp["GRAV"], "depmin": fp["DEPMIN"],
              "rho": fp["RHO"], "pwtail1": fp["PWTAIL1"], "dnorth": fp["DNORTH"], "bnaut": ip["BNAUT"],
              "inrhog": ip["INRHOG"]}
    it, fa, fc = meta["states"][-1]
    ac2 = np.fromfile(os.path.join(d, fa), "<f4")
    cols = np.fromfile(os.path.join(d, fc), "<f4").reshape(4, mcgrd)
    exp = {q: np.fromfile(os.path.join(d, f), "<u4") for q, f in meta["qty"]}
    return grid, params, [q for q, _ in meta["qty"]], ac2, cols, exp


def o1_mismatches(values, quantities, exp):
    bad = {}
    for i, q in enumerate(quantities):
        v = values[0, :, i].view(np.uint32)
        e = exp[q]
        ov = np.array([sb.OVEXCV[q]], np.float32).view(np.uint32)[0]
        ok = np.where(e == SENT, v == ov, (v == e) & (v != ov))
        if not ok.all():
            bad[q] = int((~ok).sum())
    return bad


# ---- synthetic problem (P7 / P8): every node wet, random spectra; the cpu plan is the reference ---------------------
def synth(mx, my, nslot, seed, mdc=36, msc=31):
    rng = np.random.default_rng(seed)
    n = mx * my
    mcgrd = n + 1
    th = (2 * np.pi * (np.arange(mdc) + 0.5) / mdc).astype(np.float32)
    spcdir = np.zeros(mdc * 6, np.float32)
    spcdir[:mdc], spcdir[mdc:2 * mdc], spcdir[2 * mdc:3 * mdc] = th, np.cos(th), np.sin(th)
    sig = np.geomspace(0.25, 3.1, msc).astype(np.float32)
    grid = {"mxc": mx, "myc": my, "mcgrd": mcgrd, "mdc": mdc, "msc": msc,
            "kgrpnt": np.arange(2, n + 2, dtype=np.int32), "spcsig": sig, "spcdir": spcdir}
    params = {"ddir": float(np.float32(2 * np.pi / mdc)), "frintf": float(np.log(sig[1] / sig[0])), "pwtail1": 4.0,
              "pi": float(np.float32(np.pi)), "depmin": 0.05, "rho": 1025.0, "grav": 9.81, "bnaut": 1, "inrhog": 0}
    ac2 = (rng.random(nslot * mcgrd * mdc * msc, dtype=np.float32) * np.float32(1e-2))
    cols = np.empty((4, nslot * mcgrd), np.float32)
    cols[0] = 1.0 + 19.0 * rng.random(nslot * mcgrd, dtype=np.float32)  # DEP2: every node wet
    cols[1:] = rng.random((3, nslot * mcgrd), dtype=np.float32)
    return grid, params, ac2, cols


def raises(fn, exc):
    try:
        fn()
    except exc:
        return True
    except Exception as e:  # noqa: BLE001  (wrong exception type = not the specified refusal)
        print(f"  unexpected {type(e).__name__}: {e}")
        return False
    return False


def native_live():
    f = getattr(sb.roi, "native_live", None)
    return f() if f else None


def test_lifetime_cpu():
    """P7 (cpu)."""
    chk = {}
    grid, params, ac2, cols = synth(8, 6, 2, 11)
    mc = grid["mcgrd"]
    roi = np.arange(48, dtype=np.int32)
    qty = sb.CANONICAL9 + ["PDIR"]
    ref = sb.RoiPlan(grid, params, roi, qty, capacity=2, backend="cpu")
    ref.extract(ref.state(ac2, cols[0], qb=cols[1], dsxs=cols[2], ubot=cols[3]), [0, 1])
    exp = ref.download()
    ref.close()
    one = sb.RoiPlan(grid, params, roi, qty, capacity=1, backend="cpu")
    chk["outputs_gt_capacity_refused"] = raises(lambda: one.outputs(2), ValueError)
    chk["outputs_negative_refused"] = raises(lambda: one.outputs(-1), ValueError)
    chk["outputs_non_integer_refused"] = raises(lambda: one.outputs(1.5), (ValueError, TypeError))
    chk["download_gt_capacity_refused"] = raises(lambda: one.download(2), (ValueError, sb.SwgRoiError))
    o1 = one.outputs(1)
    chk["outputs_capacity_ok"] = o1["values"].shape == (1, roi.size, len(qty)) and o1["values"].nbytes == \
        one.sizes(1)["values_bytes"]
    del o1
    # state extents / dtypes / devices
    st0 = cols[0][:mc]
    chk["ac2_short_refused"] = raises(
        lambda: one.extract(one.state(ac2[:mc * 36 * 31 - 1], st0, qb=cols[1], dsxs=cols[2], ubot=cols[3]), [0]),
        ValueError)
    chk["col_short_refused"] = raises(
        lambda: one.extract(one.state(ac2, cols[0][:mc - 1], qb=cols[1], dsxs=cols[2], ubot=cols[3]), [0]),
        ValueError)
    chk["ac2_float64_refused"] = raises(
        lambda: one.state(ac2.astype(np.float64), st0, qb=cols[1], dsxs=cols[2], ubot=cols[3]), ValueError)
    chk["ac2_strided_refused"] = raises(
        lambda: one.state(ac2[::2], st0, qb=cols[1], dsxs=cols[2], ubot=cols[3]), ValueError)
    chk["device_buffer_into_cpu_plan_refused"] = raises(
        lambda: one.state(sb.Buffer(0x1000, ac2.shape, np.float32, kDLCUDA), st0, qb=cols[1], dsxs=cols[2],
                          ubot=cols[3]), ValueError)
    two = sb.RoiPlan(grid, params, roi, qty, capacity=2, backend="cpu")
    st1 = two.state(ac2[:mc * 36 * 31], st0, qb=cols[1][:mc], dsxs=cols[2][:mc], ubot=cols[3][:mc])  # one slot
    chk["slot_beyond_state_refused"] = raises(lambda: two.extract(st1, [1]), ValueError)
    chk["slot_inside_state_ok"] = two.extract(st1, [0]) == 1
    chk["foreign_plan_state_refused"] = raises(lambda: one.extract(st1, [0]), ValueError)
    two.close()
    # closed plan: every call refused, never a stale address
    one.close()
    one.close()  # idempotent
    for name, fn in (("outputs", lambda: one.outputs(1)), ("state", lambda: one.state(ac2, st0)),
                     ("extract", lambda: one.extract(st1, [0])), ("download", lambda: one.download(1)),
                     ("sizes", lambda: one.sizes()), ("counters", lambda: one.counters())):
        chk[f"closed_{name}_refused"] = raises(fn, ValueError)
    # views and an unconsumed capsule outliving `with RoiPlan(...)`
    gc.collect()
    base = native_live()
    with sb.RoiPlan(grid, params, roi, qty, capacity=2, backend="cpu") as p:
        p.extract(p.state(ac2, cols[0], qb=cols[1], dsxs=cols[2], ubot=cols[3]), [0, 1])
        v = np.from_dlpack(p.outputs(2)["values"])
        cap = p.outputs(2)["values"].__dlpack__()
        wm = p.outputs()["wet_mask"]
    chk["closed_after_with"] = raises(lambda: p.outputs(1), ValueError)
    gc.collect()
    mid = native_live()
    chk["native_plan_kept_while_exported"] = base is not None and mid["plan"] == base["plan"] + 1
    chk["numpy_view_valid_after_close"] = np.array_equal(v.view(np.uint32), exp["values"].view(np.uint32))
    del v
    b2 = from_dlpack(cap)
    chk["capsule_valid_after_close"] = np.array_equal(np.from_dlpack(b2).view(np.uint32),
                                                      exp["values"].view(np.uint32))
    chk["buffer_valid_after_close"] = np.array_equal(wm.numpy(), exp["wet_mask"])
    del b2, cap
    gc.collect()
    chk["native_plan_kept_by_last_view"] = base is not None and native_live()["plan"] == base["plan"] + 1
    del wm
    gc.collect()
    chk["native_plan_freed_after_last_view"] = base is not None and native_live()["plan"] == base["plan"]
    failed = [k for k, v in chk.items() if not v]
    record("P7_lifetime_bounds_cpu", not failed, checks=len(chk), failed=failed)


def _cuda_helpers():
    L = sb.lib()
    for name, res, args in (("swg_roi_dev_stream_create", C.c_int32, [C.POINTER(C.c_void_p)]),
                            ("swg_roi_dev_stream_destroy", C.c_int32, [C.c_void_p]),
                            ("swg_roi_dev_stream_synchronize", C.c_int32, [C.c_void_p]),
                            ("swg_roi_dev_copy_async", C.c_int32, [C.c_void_p, C.c_void_p, C.c_int64, C.c_int32,
                                                                   C.c_void_p])):
        f = getattr(L, name)
        f.restype, f.argtypes = res, args
    return L


def test_streams_cuda():
    """P8 (cuda)."""
    L = _cuda_helpers()
    chk = {}
    n = 8
    grid, params, ac2, cols = synth(64, 48, 2 * n, 23)
    mc = grid["mcgrd"]
    roi = np.arange(64 * 48, dtype=np.int32)
    qty = list(A.QTY)
    sparse = np.array([0, 777, roi.size - 1], np.int32)
    aact, bact = list(range(n)), list(range(2 * n - 1, n - 1, -1))
    ref = sb.RoiPlan(grid, params, roi, qty, capacity=2 * n, backend="cpu", sparse=sparse)
    rst = ref.state(ac2, cols[0], qb=cols[1], dsxs=cols[2], ubot=cols[3], col_slot_stride=mc)
    ref.extract(rst, aact)
    ra = ref.download()
    ref.extract(rst, bact)
    rb = ref.download()
    ref.close()
    chk["references_differ"] = not np.array_equal(ra["values"], rb["values"])
    sa, sb_ = C.c_void_p(), C.c_void_p()
    A.check(L.swg_roi_dev_stream_create(C.byref(sa)), "stream A")
    A.check(L.swg_roi_dev_stream_create(C.byref(sb_)), "stream B")
    sA, sB = sa.value, sb_.value
    dac2 = sb.DeviceArray.from_host(ac2)
    dcols = sb.DeviceArray.from_host(cols)
    cp = dcols.ptr
    p = sb.RoiPlan(grid, params, roi, qty, capacity=2 * n, backend="cuda", sparse=sparse)
    st = p.state(dac2, cp, qb=cp + 4 * cols.shape[1], dsxs=cp + 8 * cols.shape[1], ubot=cp + 12 * cols.shape[1],
                 col_slot_stride=mc)
    vb = ra["values"].nbytes

    def same(got, want):
        return np.array_equal(np.asarray(got).view(np.uint32), np.asarray(want).view(np.uint32))

    def read_on_b(view):  # the view (not just its address) stays alive until the copy has finished
        h = np.empty(ra["values"].shape, np.float32)
        A.check(L.swg_roi_dev_copy_async(h.ctypes.data, view.ptr, vb, A.COPY_D2H, sB), "copy_async")
        A.check(L.swg_roi_dev_stream_synchronize(sB), "sync B")
        return h

    ok_exp, ok_imp, ok_two, ok_dl = [], [], [], []
    for _ in range(3):
        # plan outputs hold B's result, then A rewrites them on stream A; consumer on stream B
        p.extract(st, bact, stream=sB)
        ok_dl.append(same(p.download(stream=sB)["values"], rb["values"]))
        p.extract(st, aact, stream=sA)
        cap = p.outputs(n)["values"].__dlpack__(stream=sB)          # producer side: B waits for the extraction
        ok_exp.append(same(read_on_b(from_dlpack(cap, synchronized=True)), ra["values"]))
        p.extract(st, bact, stream=sA)
        try:
            imp = from_dlpack(p.outputs(n)["values"], stream=sB)     # consumer side: hands its stream to the producer
            ok_imp.append(same(read_on_b(imp), rb["values"]))
        except TypeError as e:
            print(f"  from_dlpack(stream=) unsupported: {e}")
            ok_imp.append(False)
        # back-to-back on two streams: A then B (different active lists), read on B
        p.extract(st, aact, stream=sA)
        p.extract(st, bact, stream=sB)
        ok_two.append(same(p.download(stream=sB)["values"], rb["values"]))
    imp = None  # the last imported view holds the plan (correctly)
    chk["download_on_stream_b"] = all(ok_dl)
    chk["dlpack_export_stream_handoff"] = all(ok_exp)
    chk["dlpack_import_stream_handoff"] = all(ok_imp)
    chk["two_stream_back_to_back"] = all(ok_two)
    chk["raw_cuda_capsule_refused"] = raises(lambda: from_dlpack(p.outputs(1)["values"].__dlpack__(stream=sB)),
                                             BufferError)
    chk["cuda_stream0_refused"] = raises(lambda: p.outputs(1)["values"].__dlpack__(stream=0), BufferError)
    chk["host_stream_refused"] = raises(lambda: sb.Buffer(ac2.ctypes.data, ac2.shape, np.float32, kDLCPU,
                                                          owner=ac2).__dlpack__(stream=5), BufferError)
    # temporary DLPack views of the state and a freed DeviceArray stay alive until the extraction is complete
    gc.collect()
    base = native_live()
    tmp = sb.DeviceArray.from_host(ac2)
    p.extract(p.state(from_dlpack(tmp), cp, qb=cp + 4 * cols.shape[1], dsxs=cp + 8 * cols.shape[1],
                      ubot=cp + 12 * cols.shape[1], col_slot_stride=mc, stream=sA), aact, stream=sA)
    tmp.free()
    del tmp
    gc.collect()
    held = native_live()
    chk["state_kept_until_complete"] = base is not None and held["device"] == base["device"] + 1
    sync = getattr(p, "synchronize", None)
    if sync is not None:
        sync()
    gc.collect()
    chk["state_released_after_complete"] = base is not None and native_live()["device"] == base["device"]
    chk["kept_state_result"] = same(p.download()["values"], ra["values"])
    # freed DeviceArray refused everywhere
    dead = sb.DeviceArray.from_host(cols)
    dead.free()
    chk["freed_devicearray_state_refused"] = raises(lambda: p.state(dac2, dead), ValueError)
    chk["freed_devicearray_export_refused"] = raises(lambda: dead.__dlpack__(), BufferError)
    chk["freed_devicearray_to_host_refused"] = raises(lambda: dead.to_host(), ValueError)
    chk["cuda_outputs_gt_capacity_refused"] = raises(lambda: p.outputs(2 * n + 1), ValueError)
    # a live capsule (and a DeviceArray export) outliving the closed plan / freed array
    p.extract(st, aact, stream=sA)
    cap = p.outputs(n)["values"].__dlpack__(stream=sB)
    acap = dac2.__dlpack__()
    del st  # the state view holds dac2 too
    gc.collect()
    base = native_live()
    p.close()
    dac2.free()
    gc.collect()
    mid = native_live()
    chk["closed_cuda_outputs_refused"] = raises(lambda: p.outputs(1), ValueError)
    chk["native_kept_while_exported"] = base is not None and mid["plan"] == base["plan"] and \
        mid["device"] == base["device"]
    chk["capsule_after_close"] = same(read_on_b(from_dlpack(cap, synchronized=True)), ra["values"])
    hb = np.empty(ac2.shape, np.float32)
    ab = from_dlpack(acap, synchronized=True)
    A.check(L.swg_roi_dev_copy(hb.ctypes.data, ab.ptr, hb.nbytes, A.COPY_D2H), "copy")
    chk["devicearray_capsule_after_free"] = same(hb, ac2)
    del cap, ab, acap
    gc.collect()
    end = native_live()
    chk["native_freed_after_last_capsule"] = base is not None and end["plan"] == base["plan"] - 1 and \
        end["device"] == base["device"] - 1
    if not chk["native_freed_after_last_capsule"]:
        print(f"  native live: base {base} after-close {mid} end {end}")
    dcols.free()
    L.swg_roi_dev_stream_destroy(sA)
    L.swg_roi_dev_stream_destroy(sB)
    failed = [k for k, v in chk.items() if not v]
    record("P8_cuda_streams_lifetime", not failed, checks=len(chk), failed=failed)


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    fx, outp = sys.argv[1], sys.argv[2]
    want_cuda = "--cuda" in sys.argv[3:]
    L = sb.lib()
    if "--synthetic-only" in sys.argv[3:]:
        return finish(fx, outp, want_cuda)
    # P1
    ok = (L.swg_roi_abi_version() == A.ABI_VERSION and C.sizeof(A.PeakWitness) == 44 and C.sizeof(A.Outputs) == 32
          and C.sizeof(A.State) == 80 and C.sizeof(A.Grid) == 48 and C.sizeof(A.Receipt) == 120)
    record("P1_library_abi_layout", ok, lib=os.path.basename(L.path), cuda=bool(L.swg_roi_have_cuda()),
           sizes=[C.sizeof(A.PeakWitness), C.sizeof(A.Outputs), C.sizeof(A.State), C.sizeof(A.Grid), C.sizeof(A.Receipt)])

    grid, params, qty, ac2, cols, exp = load_bundle(fx)
    nnode = grid["mxc"] * grid["myc"]
    roi = np.arange(nnode, dtype=np.int32)
    sparse = np.array([0, nnode // 2, nnode - 1], np.int32)
    # P2
    plan = sb.RoiPlan(grid, params, roi, qty, capacity=1, backend="cpu", sparse=sparse)
    st = plan.state(ac2, cols[0], qb=cols[1], dsxs=cols[2], ubot=cols[3])
    plan.extract(st, [0])
    cpu = plan.download()
    bad = o1_mismatches(cpu["values"], qty, exp)
    record("P2_cpu_python_eq_swan_serial", not bad, nodes=nnode, quantities=len(qty), mismatches=bad)

    # P3 host DLPack
    outs = plan.outputs(1)
    v_np = np.from_dlpack(outs["values"])           # numpy consumer (versioned capsule when numpy asks for it)
    zero_copy = v_np.ctypes.data == outs["values"].ptr
    same = np.array_equal(v_np.view(np.uint32), cpu["values"].view(np.uint32))
    b = from_dlpack(ac2)                            # swg_batch consumer of a numpy producer (legacy/versioned capsule)
    imp_ok = b.ptr == ac2.ctypes.data and b.device_type == kDLCPU and b.shape == ac2.shape
    plan2 = sb.RoiPlan(grid, params, roi, qty, capacity=1, backend="cpu", sparse=sparse)
    plan2.extract(plan2.state(sb.Buffer(ac2.ctypes.data, ac2.shape, np.float32, kDLCPU, owner=ac2), cols[0], qb=cols[1],
                              dsxs=cols[2], ubot=cols[3]), [0])
    same2 = np.array_equal(plan2.download()["values"].view(np.uint32), cpu["values"].view(np.uint32))
    cap = outs["values"].__dlpack__()                # legacy capsule, consumed by swg_batch
    b2 = from_dlpack(cap)
    legacy_ok = b2.ptr == outs["values"].ptr
    del b2, cap
    # nested release (gate regression): a view consumed from our own capsule is the owner of a re-export; releasing
    # the outer view runs the inner view's deleter from inside the first deleter.  Run in a child with a timeout: a
    # re-entrant lock deadlock would otherwise hang this process at exit.
    child = ("import sys, numpy as np; sys.path.insert(0, sys.argv[1]); from swg_batch.dlpack import from_dlpack\n"
             "a = np.arange(8, dtype=np.float32)\n"
             "for versioned in (False, True):\n"
             "    v = from_dlpack(a)\n"
             "    for depth in range(4):\n"
             "        v = from_dlpack(v.__dlpack__(max_version=(1, 0) if versioned else None))\n"
             "    ok = np.array_equal(np.from_dlpack(v), a)\n"
             "    del v\n"
             "print('nested_ok' if ok else 'nested_bad')\n")
    try:
        r = subprocess.run([sys.executable, "-c", child, os.path.join(HERE, "..", "..", "python")], capture_output=True,
                           text=True, timeout=60)
        nested_ok = r.returncode == 0 and r.stdout.strip() == "nested_ok"
    except subprocess.TimeoutExpired:
        nested_ok = False
    record("P3_dlpack_host", zero_copy and same and imp_ok and same2 and legacy_ok and nested_ok,
           numpy_zero_copy=zero_copy, numpy_equal=same, import_numpy=imp_ok, state_via_dlpack_equal=same2,
           legacy_capsule=legacy_ok, nested_release_no_deadlock=nested_ok)
    del v_np, outs

    # P6 guards and refusals (cpu)
    g_ok = []
    for kw in ({"alpc_deg": 30.0}, {"numobs": 2}, {"lsetup": 1}, {"icur": 1}, {"nstatc": 1}):
        try:
            sb.guards.validate_config(**kw)
            g_ok.append(False)
        except sb.SwgRoiError as e:
            g_ok.append(e.status == A.E_UNSUPPORTED)
    g_ok.append(sb.guards.validate_config(kspher=1) == "admitted")
    pn = np.zeros(40, np.float32)
    pn[[1, 0, 14, 3, 20]] = [0.005, 0.01, 0.005, 99.5, 1.0]
    r = sb.guards.receipt(pn, 15, 15, 99.6, True)
    g_ok.append(r["drel"] == np.float32(0.01) and r["npnts"] == np.float32(99.5) and r["stopc_kind"] == 1)
    sig, d1 = grid["spcsig"], grid["spcdir"][:grid["mdc"]]
    g_ok.append(sb.guards.validate_nestbnd(np.zeros((2, sig.size * d1.size), np.float32), [0, 1], [0, 1], sig, d1, sig, d1)
                == "admitted")
    try:
        sig2 = sig.copy()
        sig2[3] = np.nextafter(sig2[3], np.float32(1))
        sb.guards.validate_nestbnd(np.zeros((2, sig.size * d1.size), np.float32), [0, 1], [0, 1], sig2, d1, sig, d1)
        g_ok.append(False)
    except sb.SwgRoiError as e:
        g_ok.append(e.status == A.E_UNSUPPORTED)
    try:
        sb.guards.validate_bottom_coef(1, np.full(10, 0.038, np.float32))
        g_ok.append(False)
    except sb.SwgRoiError as e:
        g_ok.append(e.status == A.E_UNSUPPORTED)
    for bad_p in ({"icur": 1}, {"alcq": 0.1}, {"optg": 3}):
        try:
            sb.RoiPlan(grid, {**params, **bad_p}, roi, qty, capacity=1)
            g_ok.append(False)
        except sb.SwgRoiError as e:
            g_ok.append(e.status == A.E_UNSUPPORTED)
    record("P6_guards_and_refusals", all(g_ok), checks=len(g_ok), failed=[i for i, v in enumerate(g_ok) if not v])

    # P5 tiler (model)
    t_ok, tnote = [], {}
    for prof in sb.tiler.PROFILES:
        m = sb.tiler.model(prof)
        for gib in (11, 32):
            d, tiles = sb.tiler.plan(m, 100, gib << 30)
            t_ok.append(sum(tiles) == 100 and d["peak_bytes"] <= gib << 30 and max(tiles) - min(tiles) <= 1)
            tnote[f"{prof}@{gib}GiB"] = [d["max_resident"], d["ntiles"], d["tile_max"]]
    record("P5_tiler_profiles", all(t_ok), plans=tnote)

    if want_cuda:
        if not sb.have_cuda():
            record("P4_cuda", False, error="no CUDA device")
        else:
            # P4: DeviceArray state + DLPack-imported device state
            dac2 = sb.DeviceArray.from_host(ac2)
            dcols = sb.DeviceArray.from_host(cols)
            pc = sb.RoiPlan(grid, params, roi, qty, capacity=2, backend="cuda", sparse=sparse)
            colp = dcols.ptr
            stc = pc.state(dac2, colp, qb=colp + 4 * grid["mcgrd"], dsxs=colp + 8 * grid["mcgrd"],
                           ubot=colp + 12 * grid["mcgrd"])
            pc.extract(stc, [1 - 1])
            gpu = pc.download()
            eq = all(np.array_equal(np.asarray(gpu[k]).view(np.uint8), np.asarray(cpu[k]).view(np.uint8)) for k in cpu)
            # state given as a DLPack capsule producer (kDLCUDA)
            stc2 = pc.state(from_dlpack(dac2), colp, qb=colp + 4 * grid["mcgrd"], dsxs=colp + 8 * grid["mcgrd"],
                            ubot=colp + 12 * grid["mcgrd"])
            pc.extract(stc2, [0])
            eq2 = np.array_equal(pc.download()["values"].view(np.uint32), cpu["values"].view(np.uint32))
            # plan outputs exported as kDLCUDA and read back through the imported pointer
            ob = pc.outputs(1)["values"]
            imp = from_dlpack(ob)
            host = np.empty(imp.shape, np.float32)
            A.check(L.swg_roi_dev_copy(host.ctypes.data, imp.ptr, host.nbytes, A.COPY_D2H), "dev_copy")
            dl_ok = imp.device_type == kDLCUDA and imp.ptr == ob.ptr and np.array_equal(host.view(np.uint32),
                                                                                         cpu["values"].view(np.uint32))
            refused = False
            try:
                pc.state(ac2, cols[0])  # host numpy into a CUDA plan
            except ValueError:
                refused = True
            record("P4_cuda_python", eq and eq2 and dl_ok and refused, cuda_eq_cpu=eq, dlpack_state_eq=eq2,
                   dlpack_export_device=dl_ok, host_state_refused=refused, counters=pc.counters())
            del imp, ob
            pc.close()
            dac2.free()
            dcols.free()
            # P5 device: plan TNF-MEDA-10 against the real free VRAM and allocate the planned tile for real
            reserve = 512 << 20
            budget, total = sb.tiler.device_budget(0)
            nx, ny, nroi, nsp = sb.tiler.PROFILES["TNF-MEDA-10"]
            m = sb.tiler.model("TNF-MEDA-10", reserve_bytes=reserve, npoint=nx * ny + 1)  # MCGRD = nodes + dummy k=1
            d, tiles = sb.tiler.plan(m, 100, budget)
            per_case_ac2 = d["bytes_ac2_per_case"]
            blocks, oom = [], None
            try:
                blocks.append(sb.DeviceArray((d["tile_max"] * d["bytes_per_case"] // 4,), np.float32))
                blocks.append(sb.DeviceArray(((d["bytes_shared"] - reserve) // 4,), np.float32))
            except sb.SwgRoiError as e:
                oom = str(e)
            ran = False
            if oom is None:
                # one extraction over the allocated tile (AC2 slots inside the first block; zero-initialised is not
                # guaranteed, so the state is cleared through a host copy of one slot's columns only: DEP2 <= DEPMIN
                # everywhere makes every node dry, which reads no spectrum -> deterministic OVEXCV everywhere)
                mg = {"mxc": nx, "myc": ny, "mcgrd": nx * ny + 1, "mdc": 36, "msc": 31,
                      "kgrpnt": np.arange(2, nx * ny + 2, dtype=np.int32), "spcsig": np.geomspace(0.25, 3.1, 31).astype(np.float32),
                      "spcdir": np.zeros(36 * 6, np.float32)}
                base = blocks[0].ptr
                npnt = mg["mcgrd"]
                col_base = base + d["tile_max"] * per_case_ac2  # columns after the AC2 slots
                zeros = np.zeros(npnt * d["tile_max"], np.float32)
                A.check(L.swg_roi_dev_copy(col_base, zeros.ctypes.data, zeros.nbytes, A.COPY_H2D), "clear DEP2")
                rng = np.random.default_rng(5)
                roi_m = rng.choice(nx * ny, nroi, replace=False).astype(np.int32)
                pm = sb.RoiPlan(mg, params, roi_m, sb.CANONICAL9 + ["PDIR"], capacity=d["tile_max"], backend="cuda")
                stm = pm.state(base, col_base, qb=col_base, dsxs=col_base, ubot=col_base,
                               ac2_slot_stride=per_case_ac2 // 4, col_slot_stride=npnt)
                pm.extract(stm, list(range(d["tile_max"])))
                res = pm.download()
                ovs = np.array([sb.OVEXCV[q] for q in sb.CANONICAL9 + ["PDIR"]], np.float32)
                ran = bool((res["values"] == ovs).all() and res["wet_mask"].sum() == 0)
                pm.close()
            for blk in blocks:
                blk.free()
            record("P5_tiler_device_allocation", oom is None and ran, budget_free=budget, total=total,
                   tile_max=d["tile_max"], ntiles=d["ntiles"], bytes_per_case=d["bytes_per_case"],
                   allocated=d["tile_max"] * d["bytes_per_case"] + d["bytes_shared"] - reserve, oom=oom,
                   extraction_on_tile=ran)
    return finish(fx, outp, want_cuda)


def finish(fx, outp, want_cuda):
    for name, fn in (("P7_lifetime_bounds_cpu", test_lifetime_cpu),
                     ("P8_cuda_streams_lifetime", test_streams_cuda if want_cuda else None)):
        if fn is None:
            continue
        try:
            fn()
        except Exception as e:  # noqa: BLE001  (a crash of a test is its failure, recorded)
            record(name, False, error=f"{type(e).__name__}: {e}")
    allok = all(v["pass"] for v in RESULTS.values())
    json.dump({"format": "swg-roi-python-1", "fixture": os.path.basename(fx.rstrip("/")), "tests": RESULTS,
               "pass": allok}, open(outp, "w"), indent=1)
    print(f"[test_python] {'PASS' if allok else 'FAIL'}")
    sys.exit(0 if allok else 1)


if __name__ == "__main__":
    main()
