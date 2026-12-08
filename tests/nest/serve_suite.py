#!/usr/bin/env python3
"""swg-serve suite (lane m1b-canairy-serve): oracle parity through the daemon, 12-pair warm parent → nest
chain, cross-backend digests, cross-job isolation (warm == cold), token semantics (FINDINGS S13), ingest of
pre-transformed boundaries (canAIry_waves ABI req (d)), the negative protocol suite and warm timings.

usage: serve_suite.py --config CFG.json --out RESULT.json

CFG = {
  "bin": swg-serve under test, "backend": "cuda"|"cpu",
  "ref_bin": clean swg-serve for the cross-backend reference (run with --backend cpu),
  "scratch": a fresh directory (created and removed here; /dev/shm recommended),
  "roots": [extra allowed roots holding the parent files],
  "chain": {"parent": P, "plan": N},          the 12-pair chain runs on this parent/plan
  "small": P2,                                 parent used for raw-state payload tests (small AC2)
  "parents": [{"name", "capsule", "hotfile", "xoffs", "yoffs", "nautical",
               "nests": [{"plan", "ngrid": {xpn, ypn, alpn, xlenn, ylenn, mxn, myn}, "reference"}]}],
  "oom": true                                  (cuda only) real device OOM in load_parent / plan leaves no trace
  "fault_bin": swg-serve_fault                 (cuda only) injected failure at every device allocation site
}
r1 closures (review m2-f1-serve-block-2026-12-06, lane C): hotfile binding (same-shape hotfiles with other
frequencies / directions / coordinates, wrong xoffs/yoffs), confined I/O (symlinked '.part' sibling, symlinked
target, symlinked directory, leaf symlink, fifo), transaction-scoped device ownership (OOM, injected faults),
live token preserved by a refused re-ingest.
Only the python standard library is used. Exit code 0 = every check passed.
"""
import argparse
import json
import os
import select
import statistics
import struct
import subprocess
import sys
import time
import zlib

CHECKS = []


def check(name, ok, **info):
    CHECKS.append(dict(name=name, ok=bool(ok), **info))
    print(f"[serve_suite] {'PASS' if ok else 'FAIL'} {name} {json.dumps(info)[:300] if info else ''}", file=sys.stderr)
    return bool(ok)


def crc_hex(b):
    return "%08x" % (zlib.crc32(b) & 0xFFFFFFFF)


def file_spec(path):
    with open(path, "rb") as f:
        b = f.read()
    return {"path": path, "bytes": len(b), "crc32": crc_hex(b)}


class Srv:
    def __init__(self, binary, backend, roots):
        cmd = [binary, "--backend", backend]
        for r in roots:
            cmd += ["--allow-root", r]
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        self.n = 0

    def raw(self, line, timeout=600):
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()
        rd, _, _ = select.select([self.p.stdout], [], [], timeout)
        if not rd:  # a hung worker is a failure, not a hung gate
            self.p.kill()
            raise RuntimeError(f"swg-serve gave no response within {timeout} s (hung)")
        out = self.p.stdout.readline()
        if not out:
            raise RuntimeError("swg-serve died (no response)")
        return json.loads(out)

    def req(self, op, **kw):
        self.n += 1
        d = {"id": self.n, "op": op}
        d.update(kw)
        t0 = time.perf_counter()
        r = self.raw(json.dumps(d))
        r["_rt_us"] = (time.perf_counter() - t0) * 1e6
        if r.get("id") != self.n:
            raise RuntimeError(f"response id mismatch: {r}")
        return r

    def must(self, op, **kw):
        r = self.req(op, **kw)
        if not r.get("ok"):
            raise RuntimeError(f"{op} failed: {r.get('error')}")
        return r

    def close(self):
        try:
            self.raw('{"op":"shutdown"}')
        except Exception:
            pass
        try:
            self.p.stdin.close()
        except Exception:
            pass
        try:
            rc = self.p.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self.p.kill()
            rc = -9
        return rc


def parse_axes(path):
    """Frequencies and directions as listed in a SWAN spectral file (for 'expect')."""
    lines = open(path).read().split("\n")
    out = {}
    i = 0
    while i < len(lines):
        k = lines[i].split()[0] if lines[i].split() else ""
        if k in ("RFREQ", "AFREQ", "NDIR", "CDIR"):
            n = int(lines[i + 1].split()[0])
            vals = [float(lines[i + 2 + j].split()[0]) for j in range(n)]
            out["freq_hz" if "FREQ" in k else "dir_deg"] = vals
            i += 2 + n
            continue
        if k == "QUANT":
            break
        i += 1
    return out


def setup(s, cfg, slots_for):
    for p in cfg["parents"]:
        r = s.must("load_parent", name=p["name"], capsule=p["capsule"], hotfile=p["hotfile"], xoffs=p["xoffs"],
                   yoffs=p["yoffs"], nautical=p["nautical"], slots=slots_for.get(p["name"], 2))
        p["_mcgrd"], p["_nbin"] = r["mcgrd"], r["mdc"] * r["msc"]
        for n in p["nests"]:
            s.must("plan", name=n["plan"], parent=p["name"], ngrid=n["ngrid"])


def nests(cfg):
    for p in cfg["parents"]:
        for n in p["nests"]:
            yield p, n


# 12 parent states (AC2*scale, DEP2+shift) of the warm chain; pair 6 (all dry → every location NODATA)
# follows a FACTOR pair and pair 7 (EFAC ≤ 1e-10 → ZERO) follows the all-dry one: a stale row bleeds there.
PAIRS = [(1.0, 0.0), (0.5, 0.0), (2.0, 0.0), (1.0, -0.5), (1.0, 1.0), (0.1, 0.0), (1.0, -5000.0), (1e-30, 0.0),
         (3.0, 0.25), (0.75, -0.1), (1.5, 0.0), (1.0, 0.0)]


def chain(s, cfg, digests, timing):
    P, N = cfg["chain"]["parent"], cfg["chain"]["plan"]
    res = []
    for i, (sc, sh) in enumerate(PAIRS):
        slot = 1 + i % 3
        t0 = time.perf_counter()
        d = s.must("derive_state", parent=P, to=slot, ac2_scale=sc, dep2_shift=sh, **{"from": 0})
        e = s.req("extract", plan=N, slot=slot, job=f"pair{i}")
        if not e["ok"]:  # recorded, not raised: the comparison checks name the failure
            res.append(dict(pair=i, scale=sc, shift=sh, factor=-1, zero=-1, nodata=-1, digest="EXTRACT-ERROR: " + e["error"]))
            continue
        h = s.req("handoff", token=e["token"], digest=digests)
        if not h["ok"]:
            h = dict(h, digest="HANDOFF-ERROR: " + h["error"], fetch_us=0, resident=None)
        t = (time.perf_counter() - t0) * 1e6
        res.append(dict(pair=i, scale=sc, shift=sh, factor=e["factor"], zero=e["zero"], nodata=e["nodata"],
                        digest=h.get("digest"), rt_us=t, derive_rt=d["_rt_us"], extract_rt=e["_rt_us"],
                        handoff_rt=h["_rt_us"], extract_us=e["extract_us"], finalize_us=e["finalize_us"],
                        fetch_us=h["fetch_us"], resident=h["resident"], derive_srv=d["us"], extract_srv=e["us"],
                        handoff_srv=h.get("us", 0)))
    timing.extend(res)
    return res


def cold_digest(cfg, binary, backend, roots, pair):
    s = Srv(binary, backend, roots)
    try:
        p = next(x for x in cfg["parents"] if x["name"] == cfg["chain"]["parent"])
        n = next(x for x in p["nests"] if x["plan"] == cfg["chain"]["plan"])
        s.must("load_parent", name=p["name"], capsule=p["capsule"], hotfile=p["hotfile"], xoffs=p["xoffs"],
               yoffs=p["yoffs"], nautical=p["nautical"], slots=2)
        s.must("plan", name=n["plan"], parent=p["name"], ngrid=n["ngrid"])
        sc, sh = PAIRS[pair]
        s.must("derive_state", parent=p["name"], to=1, ac2_scale=sc, dep2_shift=sh, **{"from": 0})
        e = s.must("extract", plan=n["plan"], slot=1)
        return s.must("handoff", token=e["token"], digest=True)["digest"]
    finally:
        s.close()


def negatives(s, cfg, sc):
    """Every request here must be refused with ok:false and leave the server serving."""
    P = cfg["small"]
    small = next(x for x in cfg["parents"] if x["name"] == P)
    big = next(x for x in cfg["parents"] if x["name"] == cfg["chain"]["parent"])
    st = s.must("stats")
    mc = small["_mcgrd"]
    nbin = small["_nbin"]
    # raw payload files
    ac2_ok = os.path.join(sc, "ac2_zero.f32")
    dep_ok = os.path.join(sc, "dep2_10.f32")
    with open(ac2_ok, "wb") as f:
        f.write(bytes(mc * nbin * 4))
    with open(dep_ok, "wb") as f:
        f.write(struct.pack(f"<{mc}f", *([10.0] * mc)))
    dep_nan = os.path.join(sc, "dep2_nan.f32")
    with open(dep_nan, "wb") as f:
        f.write(struct.pack(f"<{mc}f", *([10.0] * (mc - 1) + [float("nan")])))
    dep_short = os.path.join(sc, "dep2_short.f32")
    with open(dep_short, "wb") as f:
        f.write(struct.pack(f"<{mc - 1}f", *([10.0] * (mc - 1))))
    link = os.path.join(sc, "escape")
    os.symlink("/etc/hostname", link)
    okspec = file_spec(dep_ok)
    badcrc = dict(okspec, crc32="%08x" % ((int(okspec["crc32"], 16) ^ 1)))
    trunc = dict(okspec, path=dep_short)  # declares the full size, file is shorter
    ref = next(n for _, n in nests(cfg))["reference"]
    # binary boundary: a valid one, a bit-flipped one (payload CRC recomputed: the internal CRC must catch it)
    # and a truncated one
    bin_ok = os.path.join(sc, "neg_ok.swnb")
    e = s.must("extract", plan=cfg["chain"]["plan"], slot=0)
    s.must("handoff", token=e["token"], write_binary=bin_ok)
    raw = bytearray(open(bin_ok, "rb").read())
    flip = os.path.join(sc, "neg_flip.swnb")
    raw2 = bytearray(raw)
    raw2[len(raw2) // 2] ^= 0x10
    open(flip, "wb").write(raw2)
    cut = os.path.join(sc, "neg_cut.swnb")
    open(cut, "wb").write(raw[: len(raw) - 4096])
    txt = open(ref, "rb").read()
    asc_cut = os.path.join(sc, "neg_cut.asc")
    open(asc_cut, "wb").write(txt[: len(txt) // 2])
    asc_bad = os.path.join(sc, "neg_bad.asc")
    open(asc_bad, "wb").write(txt.replace(b"FACTOR", b"FACTUR", 1))
    hdr = parse_axes(ref)
    nloc_ref = big["_nloc"][cfg["chain"]["plan"]]
    J = json.dumps
    cases = [
        ("json_truncated", '{"op":"hello"'),
        ("json_not_object", "[1,2]"),
        ("json_trailing", '{"op":"hello"} x'),
        ("json_duplicate_key", '{"op":"hello","op":"stats"}'),
        ("json_nan_literal", '{"op":"derive_state","parent":"x","from":0,"to":1,"ac2_scale":NaN,"dep2_shift":0}'),
        ("json_overflow_number", '{"op":"derive_state","parent":"%s","from":0,"to":1,"ac2_scale":1e999,"dep2_shift":0}' % P),
        ("json_bad_escape", '{"op":"hel\\q"}'),
        ("json_lone_surrogate", '{"op":"hello","id":"\\ud800"}'),
        ("bad_id_type", '{"op":"hello","id":[1]}'),
        ("unknown_op", '{"op":"launch_missiles"}'),
        ("unknown_key", '{"op":"hello","verbose":true}'),
        ("missing_key", J({"op": "load_state", "parent": P, "slot": 1})),
        ("wrong_type_slot", J({"op": "extract", "plan": cfg["chain"]["plan"], "slot": "0"})),
        ("fractional_slot", J({"op": "extract", "plan": cfg["chain"]["plan"], "slot": 0.5})),
        ("slot_out_of_range", J({"op": "extract", "plan": cfg["chain"]["plan"], "slot": 15})),
        ("slot_negative", J({"op": "extract", "plan": cfg["chain"]["plan"], "slot": -1})),
        ("slot_empty", J({"op": "extract", "plan": small["nests"][0]["plan"], "slot": 1})),
        ("unknown_plan", J({"op": "extract", "plan": "nope", "slot": 0})),
        ("unknown_parent", J({"op": "derive_state", "parent": "nope", "from": 0, "to": 1, "ac2_scale": 1, "dep2_shift": 0})),
        ("derive_same_slot", J({"op": "derive_state", "parent": P, "from": 0, "to": 0, "ac2_scale": 1, "dep2_shift": 0})),
        ("derive_scale_zero", J({"op": "derive_state", "parent": P, "from": 0, "to": 1, "ac2_scale": 0, "dep2_shift": 0})),
        ("derive_scale_negative", J({"op": "derive_state", "parent": P, "from": 0, "to": 1, "ac2_scale": -1, "dep2_shift": 0})),
        ("derive_shift_inf_f32", J({"op": "derive_state", "parent": P, "from": 0, "to": 1, "ac2_scale": 1, "dep2_shift": 1e39})),
        ("plan_mxn_zero", J({"op": "plan", "name": "neg", "parent": P, "ngrid": dict(small["nests"][0]["ngrid"], mxn=0)})),
        ("plan_ngrid_unknown_key", J({"op": "plan", "name": "neg", "parent": P, "ngrid": dict(small["nests"][0]["ngrid"], zn=1)})),
        ("plan_exists", J({"op": "plan", "name": small["nests"][0]["plan"], "parent": P, "ngrid": small["nests"][0]["ngrid"]})),
        ("plan_bad_name", J({"op": "plan", "name": "../x", "parent": P, "ngrid": small["nests"][0]["ngrid"]})),
        ("parent_exists", J({"op": "load_parent", "name": P, "capsule": small["capsule"], "hotfile": small["hotfile"],
                             "xoffs": 0, "yoffs": 0, "nautical": False})),
        ("parent_hotfile_other_grid", J({"op": "load_parent", "name": "mix", "capsule": big["capsule"],
                                         "hotfile": small["hotfile"], "xoffs": 0, "yoffs": 0, "nautical": True})),
        ("parent_slots_17", J({"op": "load_parent", "name": "mix2", "capsule": small["capsule"], "hotfile": small["hotfile"],
                               "xoffs": 0, "yoffs": 0, "nautical": False, "slots": 17})),
        ("path_relative", J({"op": "ingest", "name": "neg", "ascii": {"path": "nestbnd"}})),
        ("path_dotdot", J({"op": "ingest", "name": "neg", "ascii": {"path": sc + "/../../etc/hostname"}})),
        ("path_outside_roots", J({"op": "ingest", "name": "neg", "ascii": {"path": "/etc/hostname"}})),
        ("path_symlink_escape", J({"op": "ingest", "name": "neg", "ascii": {"path": link}})),
        ("write_outside_roots", J({"op": "handoff", "token": "0123456789abcdef", "write_ascii": "/tmp/swg_nest_neg.asc",
                                   "fallback": {"ascii": {"path": ref}}})),
        ("state_ac2_size_mismatch", J({"op": "load_state", "parent": P, "slot": 1, "ac2": okspec, "dep2": okspec})),
        ("state_dep2_crc_mismatch", J({"op": "load_state", "parent": P, "slot": 1, "ac2": file_spec(ac2_ok), "dep2": badcrc})),
        ("state_dep2_truncated", J({"op": "load_state", "parent": P, "slot": 1, "ac2": file_spec(ac2_ok), "dep2": trunc})),
        ("state_dep2_nonfinite", J({"op": "load_state", "parent": P, "slot": 1, "ac2": file_spec(ac2_ok), "dep2": file_spec(dep_nan)})),
        ("state_crc_uppercase", J({"op": "load_state", "parent": P, "slot": 1, "ac2": file_spec(ac2_ok),
                                   "dep2": dict(okspec, crc32=okspec["crc32"].upper() if okspec["crc32"].upper() != okspec["crc32"] else "ABCDEF01")})),
        ("payload_unknown_key", J({"op": "load_state", "parent": P, "slot": 1, "ac2": dict(file_spec(ac2_ok), mode="x"), "dep2": okspec})),
        ("ingest_both_sources", J({"op": "ingest", "name": "neg", "ascii": {"path": ref}, "binary": file_spec(bin_ok)})),
        ("ingest_binary_bitflip", J({"op": "ingest", "name": "neg", "binary": file_spec(flip)})),
        ("ingest_binary_truncated", J({"op": "ingest", "name": "neg", "binary": file_spec(cut)})),
        ("ingest_ascii_truncated", J({"op": "ingest", "name": "neg", "ascii": {"path": asc_cut}})),
        ("ingest_ascii_malformed", J({"op": "ingest", "name": "neg", "ascii": {"path": asc_bad}})),
        ("ingest_expect_nloc", J({"op": "ingest", "name": "neg", "ascii": {"path": ref}, "expect": {"n_loc": nloc_ref + 1}})),
        ("ingest_expect_mdc", J({"op": "ingest", "name": "neg", "ascii": {"path": ref}, "expect": {"mdc": len(hdr["dir_deg"]) + 1}})),
        ("ingest_expect_msc", J({"op": "ingest", "name": "neg", "ascii": {"path": ref}, "expect": {"msc": len(hdr["freq_hz"]) - 1}})),
        ("ingest_expect_freq", J({"op": "ingest", "name": "neg", "ascii": {"path": ref},
                                  "expect": {"freq_hz": [f * 1.0001 for f in hdr["freq_hz"]]}})),
        ("ingest_expect_dir_len", J({"op": "ingest", "name": "neg", "ascii": {"path": ref}, "expect": {"dir_deg": hdr["dir_deg"][:-1]}})),
        ("ingest_expect_coord_kind", J({"op": "ingest", "name": "neg", "ascii": {"path": ref}, "expect": {"coord_kind": 2}})),
        ("token_not_hex", J({"op": "handoff", "token": "zz"})),
        ("token_uppercase", J({"op": "handoff", "token": "0123456789ABCDEF"})),
        ("token_short", J({"op": "handoff", "token": "0123456789abcde"})),
        ("token_unknown_no_fallback", J({"op": "handoff", "token": "0123456789abcdef"})),
        ("token_zero", J({"op": "handoff", "token": "0000000000000000"})),
        ("fallback_bad", J({"op": "handoff", "token": "0123456789abcdef", "fallback": {"ascii": {"path": asc_cut}}})),
        ("shutdown_with_key", '{"op":"shutdown","now":true}'),
        ("line_over_1MiB", '{"op":"hello","pad":"' + "x" * (1 << 20) + '"}'),
    ]
    refused, msgs = 0, {}
    for name, line in cases:
        r = s.raw(line)
        ok = r.get("ok") is False and isinstance(r.get("error"), str) and r["error"]
        refused += 1 if ok else 0
        msgs[name] = r.get("error") if ok else f"NOT REFUSED: {r}"
        check(f"neg:{name}", ok, error=msgs[name][:160] if isinstance(msgs[name], str) else msgs[name])
    alive = s.req("hello").get("ok") is True
    st2 = s.must("stats")
    check("neg:server_alive_after_negatives", alive)
    # the over-long line is refused before parsing (not counted as a job error)
    check("neg:error_counter", st2["errors"] - st["errors"] == len(cases) - 1, delta=st2["errors"] - st["errors"], cases=len(cases))
    # positive raw-state upload on the small parent: AC2 = 0, DEP2 = 10 → every location ZERO or static NODATA
    r = s.must("load_state", parent=P, slot=1, ac2=file_spec(ac2_ok), dep2=file_spec(dep_ok))
    e = s.must("extract", plan=small["nests"][0]["plan"], slot=1)
    h = s.must("handoff", token=e["token"], digest=True)
    check("state_upload_zero_spectra", e["factor"] == 0 and e["zero"] > 0 and e["zero"] + e["nodata"] == small["_nloc"][small["nests"][0]["plan"]],
          factor=e["factor"], zero=e["zero"], nodata=e["nodata"])
    for f in (ac2_ok, dep_ok, dep_nan, dep_short, link, bin_ok, flip, cut, asc_cut, asc_bad):
        os.remove(f)
    return len(cases), refused, h["digest"]

# ======================================================================================= r1 closures
def stat_key(st):
    return {k: st[k] for k in ("device_allocs", "device_bytes", "parents", "plans", "ingests")}


def hot_layout(raw):
    """Header record payload offsets of an UNFORMATTED SWAN hotfile (BACKUP swanpre1.ftn:6898-6933)."""
    i = 0

    def rec():
        nonlocal i
        (n,) = struct.unpack_from("<i", raw, i)
        o = i + 4
        i = o + n + 4
        return o, n

    hdr = [rec() for _ in range(5)]
    N, mxc, myc = struct.unpack_from("<3i", raw, hdr[4][0])
    coords = [rec()[0] for _ in range(N)]
    msc = struct.unpack_from("<i", raw, rec()[0])[0]
    freqs = [rec()[0] for _ in range(msc)]
    mdc = struct.unpack_from("<i", raw, rec()[0])[0]
    dirs = [rec()[0] for _ in range(mdc)]
    return dict(dims=hdr[4][0], N=N, mxc=mxc, myc=myc, coords=coords, freqs=freqs, dirs=dirs)


def hot_mutate(raw, lay, kind):
    b = bytearray(raw)
    f = lambda o: struct.unpack_from("<f", b, o)[0]
    put = lambda o, v: struct.pack_into("<f", b, o, v)
    ulp = lambda o: struct.pack_into("<I", b, o, struct.unpack_from("<I", b, o)[0] + 1)
    if kind == "freq_x1.01":  # the reviewer's probe: every frequency * 1.01, shape and KGRPNT unchanged
        for o in lay["freqs"]:
            put(o, 1.01 * f(o))
    elif kind == "freq_1ulp":
        ulp(lay["freqs"][len(lay["freqs"]) // 2])
    elif kind == "dir_shift":
        for o in lay["dirs"]:
            put(o, f(o) + 1.0)
    elif kind == "dir_1ulp":
        ulp(lay["dirs"][-1])
    elif kind == "coord_shift":
        for o in lay["coords"]:
            put(o, f(o) + 1.0)
    elif kind == "coord_1ulp_y":
        ulp(lay["coords"][lay["N"] // 2] + 4)
    elif kind == "dims_swapped":
        assert lay["mxc"] != lay["myc"]
        struct.pack_into("<3i", b, lay["dims"], lay["N"], lay["myc"], lay["mxc"])
    else:
        raise ValueError(kind)
    return bytes(b)


HOT_KINDS = ["freq_x1.01", "freq_1ulp", "dir_shift", "dir_1ulp", "coord_shift", "coord_1ulp_y", "dims_swapped"]


def r1_hotfile_binding(s, cfg, sc):
    """Class A #1: a hotfile of the capsule's shape but another spectral grid / location is refused."""
    small = next(x for x in cfg["parents"] if x["name"] == cfg["small"])
    raw = open(small["hotfile"], "rb").read()
    lay = hot_layout(raw)
    base = dict(capsule=small["capsule"], xoffs=small["xoffs"], yoffs=small["yoffs"], nautical=small["nautical"], slots=1)
    ctl = os.path.join(sc, "hf_control.hot")
    open(ctl, "wb").write(raw)
    st0 = stat_key(s.must("stats"))
    r = s.req("load_parent", name="hf_control", hotfile=ctl, **base)
    check("r1:hotfile:control_copy_accepted", r["ok"], error=r.get("error"))
    st0 = stat_key(s.must("stats"))
    cases = [(k, hot_mutate(raw, lay, k), {}) for k in HOT_KINDS]
    cases += [("xoffs_wrong", None, {"xoffs": small["xoffs"] + 0.5}), ("yoffs_wrong", None, {"yoffs": small["yoffs"] + 0.25})]
    for kind, data, over in cases:
        path = ctl
        if data is not None:
            path = os.path.join(sc, f"hf_{kind}.hot")
            open(path, "wb").write(data)
        req = dict(base, **over)
        r = s.req("load_parent", name="hf_" + kind.replace(".", "_"), hotfile=path, **req)
        st1 = stat_key(s.must("stats"))
        check(f"r1:hotfile:{kind}_refused", r["ok"] is False and st1 == st0, error=r.get("error"), stats_unchanged=st1 == st0)
        if data is not None:
            os.remove(path)
    os.remove(ctl)


def r1_confinement(s, cfg, sc, outside):
    """Class A #2a: no read or write ever leaves the allowed roots (symlinks below a root are not followed)."""
    small = next(x for x in cfg["parents"] if x["name"] == cfg["small"])
    plan = small["nests"][-1]["plan"]
    ref = small["nests"][-1]["reference"]
    tok = lambda: s.must("extract", plan=plan, slot=0)["token"]
    made = []

    def link(target, name):
        p = os.path.join(sc, name)
        os.symlink(target, p)
        made.append(p)
        return p

    # (1) the review's probe: predictable '<target>.part' sibling planted as a symlink out of the root
    for kind, key, ext in (("binary", "write_binary", "swnb"), ("ascii", "write_ascii", "asc")):
        tgt = os.path.join(sc, f"escaped.{ext}")
        leak = os.path.join(outside, f"leaked_{kind}.bin")
        link(leak, f"escaped.{ext}.part")
        r = s.req("handoff", token=tok(), **{key: tgt})
        ok = not os.path.lexists(leak) and not os.path.islink(tgt) and (r["ok"] is False or os.path.isfile(tgt))
        check(f"r1:confine:{kind}_part_symlink_no_escape", ok, resp_ok=r["ok"], error=r.get("error"),
              outside_written=os.path.lexists(leak))
        if os.path.lexists(tgt):
            made.append(tgt)
    # (2) the target itself is a (dangling) symlink out of the root: refused, nothing created outside
    leak = os.path.join(outside, "dangling_target.bin")
    tl = link(leak, "target_link.swnb")
    r = s.req("handoff", token=tok(), write_binary=tl)
    check("r1:confine:target_symlink_dangling_refused", r["ok"] is False and not os.path.lexists(leak) and os.path.islink(tl),
          resp_ok=r["ok"], error=r.get("error"))
    # (3) the target is a symlink to an existing file outside: refused, that file unchanged
    victim = os.path.join(outside, "victim.bin")
    open(victim, "wb").write(b"untouched")
    vl = link(victim, "victim_link.asc")
    r = s.req("handoff", token=tok(), write_ascii=vl)
    check("r1:confine:target_symlink_existing_refused", r["ok"] is False and open(victim, "rb").read() == b"untouched",
          resp_ok=r["ok"], error=r.get("error"))
    # (4) a directory component is a symlink out of the root: no write through it, no read through it
    dl = link(outside, "dirlink")
    r = s.req("handoff", token=tok(), write_binary=os.path.join(dl, "through.swnb"))
    check("r1:confine:dir_symlink_write_refused", r["ok"] is False and not os.path.lexists(os.path.join(outside, "through.swnb")),
          resp_ok=r["ok"], error=r.get("error"))
    open(os.path.join(outside, "copy.asc"), "wb").write(open(ref, "rb").read())
    r = s.req("ingest", name="r1_dirlink", ascii={"path": os.path.join(dl, "copy.asc")})
    check("r1:confine:dir_symlink_read_refused", r["ok"] is False, error=r.get("error"))
    # (5) a leaf symlink to a file inside the root is not followed either (no symlink below a root)
    real = os.path.join(sc, "real.asc")
    open(real, "wb").write(open(ref, "rb").read())
    made.append(real)
    il = link(real, "inlink.asc")
    r = s.req("ingest", name="r1_inlink", ascii={"path": il})
    check("r1:confine:leaf_symlink_read_refused", r["ok"] is False, error=r.get("error"))
    # (6) output into a directory that does not exist: refused
    r = s.req("handoff", token=tok(), write_binary=os.path.join(sc, "no_such_dir", "x.swnb"))
    check("r1:confine:missing_dir_refused", r["ok"] is False, error=r.get("error"))
    # (7) positive control: a plain target inside the root is published atomically and reads back
    good = os.path.join(sc, "good.swnb")
    h = s.req("handoff", token=tok(), write_binary=good, digest=True)
    made.append(good)
    ok = h["ok"] and os.path.isfile(good) and not os.path.islink(good)
    if ok:
        i = s.req("ingest", name="r1_good", binary=file_spec(good))
        d = s.req("handoff", token=i["token"], digest=True) if i["ok"] else {"ok": False}
        ok = i["ok"] and d["ok"] and d["digest"] == h["digest"]
        # overwrite of an existing regular target: allowed, atomically replaced
        h2 = s.req("handoff", token=tok(), write_binary=good)
        ok = ok and h2["ok"] and os.path.isfile(good)
    check("r1:confine:plain_target_written_and_reread", ok, error=h.get("error"))
    left = [f for f in os.listdir(sc) if ".swgtmp." in f or f.endswith(".part") and not os.path.islink(os.path.join(sc, f))]
    check("r1:confine:no_temporary_leftovers", not left, left=left)
    check("r1:confine:outside_only_test_files", sorted(os.listdir(outside)) == ["copy.asc", "victim.bin"],
          outside=sorted(os.listdir(outside)))
    for p in made:
        if os.path.lexists(p):
            os.remove(p)
    for f in os.listdir(outside):
        os.remove(os.path.join(outside, f))


def r1_fifo(cfg, roots, sc):
    """A fifo below a root is refused at once (the worker must never block on an open)."""
    small = next(x for x in cfg["parents"] if x["name"] == cfg["small"])
    s = Srv(cfg["bin"], cfg["backend"], roots)
    fifo = os.path.join(sc, "fifo.asc")
    os.mkfifo(fifo)
    try:
        r = s.raw(json.dumps({"op": "ingest", "name": "r1_fifo", "ascii": {"path": fifo}}), timeout=60)
        check("r1:confine:fifo_ascii_refused", r["ok"] is False, error=r.get("error"))
        r = s.raw(json.dumps({"op": "load_parent", "name": "r1_fifo", "capsule": small["capsule"], "hotfile": fifo,
                              "xoffs": small["xoffs"], "yoffs": small["yoffs"], "nautical": small["nautical"]}), timeout=60)
        check("r1:confine:fifo_hotfile_refused", r["ok"] is False, error=r.get("error"))
    except Exception as ex:
        check("r1:confine:fifo_ascii_refused", False, error=repr(ex))
    finally:
        s.close()
        os.remove(fifo)


def r1_reingest(s, cfg, sc):
    """Class A #2c: a refused re-ingest leaves the slot's live token valid (both backends)."""
    small = next(x for x in cfg["parents"] if x["name"] == cfg["small"])
    big = next(x for x in cfg["parents"] if x["name"] == cfg["chain"]["parent"])
    small_ref = small["nests"][-1]["reference"]
    large_ref = big["nests"][0]["reference"]
    i = s.must("ingest", name="r1_ref", ascii={"path": small_ref})
    d_ref = s.must("handoff", token=i["token"], digest=True)["digest"]
    i1 = s.must("ingest", name="r1_slot", ascii={"path": small_ref})
    st0 = stat_key(s.must("stats"))
    r = s.req("ingest", name="r1_slot", ascii={"path": large_ref})
    st1 = stat_key(s.must("stats"))
    check("r1:reingest:larger_refused", r["ok"] is False and "smaller boundary" in (r.get("error") or ""), error=r.get("error"))
    check("r1:reingest:refusal_leaves_stats", st1 == st0, before=st0, after=st1)
    h = s.req("handoff", token=i1["token"], digest=True)
    check("r1:reingest:live_token_survives_refusal", h["ok"] and h.get("digest") == d_ref, error=h.get("error"))
    # refused by 'expect' (after a successful parse): the token survives as well
    i2 = s.must("ingest", name="r1_slot", ascii={"path": small_ref})
    r = s.req("ingest", name="r1_slot", ascii={"path": small_ref}, expect={"n_loc": i2["n_loc"] + 1})
    h = s.req("handoff", token=i2["token"], digest=True)
    check("r1:reingest:expect_refusal_keeps_token", r["ok"] is False and h["ok"] and h.get("digest") == d_ref, error=h.get("error"))
    # a successful re-ingest replaces the boundary: the previous token dies, the new one is valid
    i3 = s.must("ingest", name="r1_slot", ascii={"path": small_ref})
    i4 = s.must("ingest", name="r1_slot", ascii={"path": small_ref})
    h3 = s.req("handoff", token=i3["token"])
    h4 = s.req("handoff", token=i4["token"], digest=True)
    check("r1:reingest:success_replaces_token", h3["ok"] is False and h4["ok"] and h4.get("digest") == d_ref)
    # a failed first ingest creates no slot
    bad = os.path.join(sc, "r1_bad.asc")
    open(bad, "wb").write(open(small_ref, "rb").read().replace(b"FACTOR", b"FACTUR", 1))
    n0 = s.must("stats")["ingests"]
    r = s.req("ingest", name="r1_never", ascii={"path": bad})
    check("r1:reingest:failed_first_ingest_creates_no_slot", r["ok"] is False and s.must("stats")["ingests"] == n0)
    os.remove(bad)


def r1_oom(cfg, roots):
    """Class A #2b (cuda): real device OOM in load_parent and plan frees every partial allocation; live tokens
    and stats are untouched."""
    small = next(x for x in cfg["parents"] if x["name"] == cfg["small"])
    big = next(x for x in cfg["parents"] if x["name"] == cfg["chain"]["parent"])
    n = small["nests"][-1]
    s = Srv(cfg["bin"], "cuda", roots)
    res = {}
    try:
        s.must("load_parent", name="base", capsule=small["capsule"], hotfile=small["hotfile"], xoffs=small["xoffs"],
               yoffs=small["yoffs"], nautical=small["nautical"], slots=1)
        s.must("plan", name="base_plan", parent="base", ngrid=n["ngrid"])
        te = s.must("extract", plan="base_plan", slot=0)["token"]
        tk = s.must("ingest", name="keep", ascii={"path": n["reference"]})["token"]
        # load 16-slot Canairy parents until the device is full
        failed = None
        for k in range(10):
            v0 = s.must("hello")["vram_free"]
            st0 = stat_key(s.must("stats"))
            r = s.req("load_parent", name=f"oom{k}", capsule=big["capsule"], hotfile=big["hotfile"], xoffs=big["xoffs"],
                      yoffs=big["yoffs"], nautical=big["nautical"], slots=16)
            if r["ok"]:
                continue
            st1 = stat_key(s.must("stats"))
            v1 = s.must("hello")["vram_free"]
            failed = dict(k=k, error=r.get("error"), before=st0, after=st1, vram_free_before=v0, vram_free_after=v1)
            break
        res["load_parent"] = failed
        check("r1:oom:load_parent_reached_oom", failed is not None and "out of memory" in (failed["error"] or ""), detail=failed)
        if failed:
            check("r1:oom:load_parent_no_trace", failed["before"] == failed["after"], before=failed["before"], after=failed["after"])
            dv = failed["vram_free_after"] - failed["vram_free_before"]
            check("r1:oom:load_parent_vram_returned", abs(dv) <= 64 << 20, vram_free_delta=dv)
        # plan whose device boundary (999,996 locations x MDC*MSC floats) cannot fit any more
        st0 = stat_key(s.must("stats"))
        big_ng = dict(n["ngrid"], mxn=249999, myn=249999)
        r = s.req("plan", name="huge", parent="base", ngrid=big_ng)
        st1 = stat_key(s.must("stats"))
        res["plan"] = dict(error=r.get("error"), before=st0, after=st1)
        check("r1:oom:plan_refused_no_trace", r["ok"] is False and "out of memory" in (r.get("error") or "") and st1 == st0,
              error=r.get("error"), before=st0, after=st1)
        # the live boundaries made before the failures are intact
        he = s.req("handoff", token=te, digest=True)
        hk = s.req("handoff", token=tk, digest=True)
        check("r1:oom:live_tokens_intact", he["ok"] and hk["ok"] and he.get("digest") == hk.get("digest"),
              extract=he.get("digest"), ingest=hk.get("digest"), error=he.get("error") or hk.get("error"))
    except Exception as ex:
        check("r1:oom:completed", False, error=repr(ex))
    finally:
        s.close()
    return res


def r1_fault(cfg, roots):
    """Class A #2b (cuda): an injected failure at EVERY device allocation site of load_parent / plan / ingest
    leaves device_allocs, device_bytes, parents/plans/ingests and the live tokens unchanged."""
    small = next(x for x in cfg["parents"] if x["name"] == cfg["small"])
    n = small["nests"][-1]
    s = Srv(cfg["fault_bin"], "cuda", roots)
    res = {}
    try:
        lp = dict(capsule=small["capsule"], hotfile=small["hotfile"], xoffs=small["xoffs"], yoffs=small["yoffs"],
                  nautical=small["nautical"], slots=2)
        s.must("load_parent", name="base", **lp)
        s.must("plan", name="base_plan", parent="base", ngrid=n["ngrid"])
        te = s.must("extract", plan="base_plan", slot=0)["token"]
        tk = s.must("ingest", name="keep", ascii={"path": n["reference"]})["token"]
        ops = {"load_parent": lambda k: s.req("load_parent", name=f"f{k}", **lp),
               "plan": lambda k: s.req("plan", name=f"f{k}", parent="base", ngrid=n["ngrid"]),
               "ingest": lambda k: s.req("ingest", name=f"f{k}", ascii={"path": n["reference"]})}
        for op, fn in ops.items():
            sites, bad = 0, []
            for k in range(1, 20):
                s.must("fault_arm", n=k)
                st0 = stat_key(s.must("stats"))
                r = fn(k)
                left = s.must("fault_arm", n=0)["pending"]
                st1 = stat_key(s.must("stats"))
                if r["ok"]:
                    if left == 0:
                        bad.append(f"site {k}: fault fired but the request succeeded")
                    break
                sites += 1
                if left != 0 or st1 != st0 or "out of memory" not in (r.get("error") or ""):
                    bad.append(dict(site=k, error=r.get("error"), pending=left, before=st0, after=st1))
            res[op] = dict(sites=sites, bad=bad)
            check(f"r1:fault:{op}_every_site_no_trace", sites >= 3 and not bad, sites=sites, bad=bad[:3])
        he = s.req("handoff", token=te, digest=True)
        hk = s.req("handoff", token=tk, digest=True)
        check("r1:fault:live_tokens_intact", he["ok"] and hk["ok"] and he.get("digest") == hk.get("digest"),
              error=he.get("error") or hk.get("error"))
    except Exception as ex:
        check("r1:fault:completed", False, error=repr(ex))
    finally:
        s.close()
    return res


def r1_all(cfg, roots, sc, result):
    outside = sc + "_outside"
    os.makedirs(outside, exist_ok=False)
    s = Srv(cfg["bin"], cfg["backend"], roots)
    try:
        small = next(x for x in cfg["parents"] if x["name"] == cfg["small"])
        s.must("load_parent", name=small["name"], capsule=small["capsule"], hotfile=small["hotfile"], xoffs=small["xoffs"],
               yoffs=small["yoffs"], nautical=small["nautical"], slots=1)
        for n in small["nests"]:
            s.must("plan", name=n["plan"], parent=small["name"], ngrid=n["ngrid"])
        for name, fn in (("hotfile", lambda: r1_hotfile_binding(s, cfg, sc)), ("confine", lambda: r1_confinement(s, cfg, sc, outside)),
                         ("reingest", lambda: r1_reingest(s, cfg, sc))):
            try:
                fn()
            except Exception as ex:
                check(f"r1:{name}:completed", False, error=repr(ex))
        check("r1:server_alive", s.req("hello").get("ok") is True)
    finally:
        s.close()
        for f in os.listdir(outside):
            os.remove(os.path.join(outside, f))
        os.rmdir(outside)
    r1_fifo(cfg, roots, sc)
    if cfg.get("oom"):
        result["r1_oom"] = r1_oom(cfg, roots)
    if cfg.get("fault_bin"):
        result["r1_fault"] = r1_fault(cfg, roots)



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    sc = cfg["scratch"]
    os.makedirs(sc, exist_ok=False)
    roots = [sc] + cfg.get("roots", [])
    result = {"tool": "serve_suite", "bin": cfg["bin"], "backend": cfg["backend"]}
    s = ref = None
    try:
        t_start = time.perf_counter()
        s = Srv(cfg["bin"], cfg["backend"], roots)
        hello = s.must("hello")
        result["start_to_hello_s"] = time.perf_counter() - t_start  # process start + context creation (cold, once)
        result["hello"] = {k: v for k, v in hello.items() if k not in ("id", "_rt_us")}
        check("hello", hello["protocol"] == "swg-serve/1" and hello["backend"] == cfg["backend"], backend=hello["backend"])
        slots = {cfg["chain"]["parent"]: 4, cfg["small"]: 2}
        t0 = time.perf_counter()
        setup(s, cfg, slots)
        result["setup_s"] = time.perf_counter() - t0
        for p in cfg["parents"]:
            p["_nloc"] = {}
        # --- oracle parity through the daemon (state slot 0 = the serial run's hotfile) ---------------------
        oracle_digest = {}
        for p, n in nests(cfg):
            e = s.must("extract", plan=n["plan"], slot=0)
            asc = os.path.join(sc, n["plan"] + ".asc")
            swnb = os.path.join(sc, n["plan"] + ".swnb")
            h = s.must("handoff", token=e["token"], write_ascii=asc, write_binary=swnb, digest=True)
            p["_nloc"][n["plan"]] = h["n_loc"]
            same = open(asc, "rb").read() == open(n["reference"], "rb").read()
            check(f"oracle:{n['plan']}:ascii_byte_exact", same, bytes=h["ascii_bytes"], crc=h["ascii_crc32"],
                  factor=e["factor"], zero=e["zero"], nodata=e["nodata"])
            oracle_digest[n["plan"]] = h["digest"]
            # ingest (req d): the oracle ASCII and the .swnb written above → the same boundary
            ax = parse_axes(n["reference"])
            exp = {"n_loc": h["n_loc"], "msc": h["msc"], "mdc": h["mdc"], "freq_hz": ax["freq_hz"], "dir_deg": ax["dir_deg"]}
            i1 = s.must("ingest", name="in_" + n["plan"], ascii={"path": n["reference"]}, expect=exp)
            d1 = s.must("handoff", token=i1["token"], digest=True)["digest"]
            i2 = s.must("ingest", name="in_" + n["plan"], binary=file_spec(swnb), expect=exp)
            d2 = s.must("handoff", token=i2["token"], digest=True)["digest"]
            check(f"ingest:{n['plan']}:ascii_and_binary_eq_extract", d1 == h["digest"] == d2, extract=h["digest"],
                  ascii=d1, binary=d2, parse_us=i1["parse_us"], upload_us=i1["upload_us"], bin_parse_us=i2["parse_us"])
            os.remove(asc)
            os.remove(swnb)
        st0 = s.must("stats")  # every device buffer exists from here on (parents, plans, ingest slots)
        # --- token semantics (S13) ---------------------------------------------------------------------------
        N = cfg["chain"]["plan"]
        ref_path = next(n for _, n in nests(cfg) if n["plan"] == N)["reference"]
        e1 = s.must("extract", plan=N, slot=0)
        e2 = s.must("extract", plan=N, slot=0)
        r1 = s.req("handoff", token=e1["token"])
        check("token:new_extract_invalidates_previous", not r1["ok"] and "stale" in r1["error"])
        r2 = s.req("handoff", token=e2["token"], expect={"mdc": 1})
        r3 = s.req("handoff", token=e2["token"])
        r4 = s.req("handoff", token=e2["token"])
        check("token:failed_handoff_does_not_consume", not r2["ok"] and r3["ok"] and r3["source"] == "token")
        check("token:single_consumer", not r4["ok"] and "stale" in r4["error"])
        r5 = s.req("handoff", token=e2["token"], fallback={"ascii": {"path": ref_path}}, digest=True)
        check("token:stale_with_fallback_loads_fresh", r5["ok"] and r5["source"] == "fallback" and r5["digest"] == oracle_digest[N]
              and r5["resident"] is False, source=r5.get("source"))
        # a token of one plan never resolves to another plan's boundary
        others = [n["plan"] for _, n in nests(cfg) if n["plan"] != N]
        if others:
            eo = s.must("extract", plan=others[0], slot=0)
            en = s.must("extract", plan=N, slot=0)
            ho = s.must("handoff", token=eo["token"], digest=True)
            hn = s.must("handoff", token=en["token"], digest=True)
            check("token:per_plan_identity", ho["digest"] == oracle_digest[others[0]] and hn["digest"] == oracle_digest[N]
                  and ho["origin"].startswith("extract:" + others[0]))
        # --- 12-pair warm chain: digests vs the CPU reference server, warm == cold ----------------------------
        timing = []
        warm = chain(s, cfg, True, timing)
        check("chain:pair0_eq_oracle", warm[0]["digest"] == oracle_digest[N])
        check("chain:repeat_deterministic", warm[11]["digest"] == warm[0]["digest"])
        # the digest must tell different states apart (guards against a vacuous digest)
        dd = [x["digest"] for x in warm]
        check("chain:digests_discriminate", len(set(dd)) == 11 and len(set(oracle_digest.values())) == len(oracle_digest),
              distinct=len(set(dd)), plans=len(set(oracle_digest.values())))
        nl = next(x for x in cfg["parents"] if x["name"] == cfg["chain"]["parent"])["_nloc"][N]
        check("chain:all_dry_pair_nodata", warm[6]["nodata"] == nl, nodata=warm[6]["nodata"])
        check("chain:tiny_pair_zero", warm[7]["factor"] == 0 and warm[7]["zero"] > 0, zero=warm[7]["zero"])
        ref = Srv(cfg["ref_bin"], "cpu", roots)
        setup(ref, cfg, slots)
        refc = chain(ref, cfg, True, [])
        rd = [x["digest"] for x in refc]
        wd = [x["digest"] for x in warm]
        check("chain:12_pairs_eq_cpu_reference", rd == wd, mismatches=[i for i in range(12) if rd[i] != wd[i]])
        ref.close()
        ref = None
        cold = {i: cold_digest(cfg, cfg["bin"], cfg["backend"], roots, i) for i in (6, 7, 2)}
        check("isolation:warm_eq_cold", all(cold[i] == wd[i] for i in cold),
              mismatches=[i for i in cold if cold[i] != wd[i]])
        # --- warm timing: the resident chain (no value download), 3 rounds of 12 pairs ------------------------
        tim = []
        for _ in range(3):
            chain(s, cfg, False, tim)
        st1 = s.must("stats")
        check("isolation:no_device_allocation_after_setup", st1["device_allocs"] == st0["device_allocs"]
              and st1["device_bytes"] == st0["device_bytes"], setup=st0["device_allocs"], after=st1["device_allocs"],
              bytes=st1["device_bytes"])
        # --- negative suite ---------------------------------------------------------------------------------
        ncase, nref, zdig = negatives(s, cfg, sc)
        result["negatives"] = {"cases": ncase, "refused": nref}
        def summ(xs, k):
            v = [x[k] for x in xs]
            return {"median": statistics.median(v), "max": max(v), "min": min(v), "sum": sum(v)}
        result["chain_digest_timing"] = {k: summ(timing, k) for k in ("rt_us", "derive_rt", "extract_rt", "handoff_rt", "extract_us", "fetch_us")}
        result["chain_resident_timing"] = {k: summ(tim, k) for k in ("rt_us", "derive_rt", "extract_rt", "handoff_rt", "extract_us",
                                                                    "finalize_us", "derive_srv", "extract_srv", "handoff_srv")}
        per_round = [sum(x["extract_rt"] + x["handoff_rt"] for x in tim[r * 12:(r + 1) * 12]) for r in range(3)]
        result["twelve_pair_extract_handoff_us"] = {"rounds": per_round, "best": min(per_round)}
        result["pairs"] = warm
        result["cold_digests"] = cold
        result["stats"] = {k: v for k, v in s.must("stats").items() if k not in ("id", "_rt_us")}
        rc = s.close()
        s = None
        check("shutdown_clean", rc == 0, rc=rc)
        r1_all(cfg, roots, sc, result)
    except Exception as ex:  # a crash is a failure with its message
        check("suite_completed", False, error=repr(ex))
    finally:
        for x in (s, ref):
            if x:
                x.close()
        if os.path.isdir(sc):
            for f in os.listdir(sc):
                os.remove(os.path.join(sc, f))
            os.rmdir(sc)
        if os.path.isdir(sc + "_outside"):
            for f in os.listdir(sc + "_outside"):
                os.remove(os.path.join(sc + "_outside", f))
            os.rmdir(sc + "_outside")
    result["checks"] = CHECKS
    result["n_checks"] = len(CHECKS)
    result["n_fail"] = sum(1 for c in CHECKS if not c["ok"])
    result["pass"] = result["n_fail"] == 0 and len(CHECKS) > 0
    with open(a.out, "w") as f:
        json.dump(result, f, indent=1)
    print(json.dumps({"pass": result["pass"], "n_checks": result["n_checks"], "n_fail": result["n_fail"]}))
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
