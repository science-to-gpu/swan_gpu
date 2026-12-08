#!/usr/bin/env python3
"""Fail-first regressions for critic m1b-m1pos Pass 2 A2 (solver-owned parent slot ownership + rollback).

  serve_slot_probe.py <swg-serve_val> <cpu|cuda> <allow_root> <nest_capsule> <out.json>

(a) load_state with finite, correctly sized AC2/DEP2 into a solver-owned (load_m1pos as_parent) parent slot is
    REFUSED with zero counter movement; extract still refuses ("state slot empty"); after a solve it is still
    refused and the published state is unchanged.
(b) solve + extract the nest, then a solve_m1pos that is refused (eight-location boundary: BGRIDP index out of
    range) leaves the published slot intact: the next extract succeeds with the same FACTOR/ZERO/NODATA counts
    and the same boundary digest as before the refused solve.
Exit 0 = both pass, 1 = a regression, 2 = harness problem. Payload files are sparse and deleted on exit.
"""
import json, math, os, subprocess, sys, zlib


def _sf(s):
    v = float(s)
    if not math.isfinite(v):
        raise ValueError(s)
    return v


def _sc(s):
    raise ValueError(s)


def _nd(pairs):
    d = {}
    for k, v in pairs:
        if k in d:
            raise ValueError(k)
        d[k] = v
    return d


def loads_strict(s):
    return json.loads(s, parse_float=_sf, parse_constant=_sc, object_pairs_hook=_nd)


CTR = ("device_allocs", "device_bytes", "tokens_issued", "tokens_consumed", "stale_tokens", "parents", "plans", "ingests")


def ctr(r):
    return {k: r.get(k) for k in CTR}


def zero_payload(path, nbytes):
    """Sparse all-zero (finite) payload of exactly nbytes: no disk blocks, CRC computed in chunks."""
    with open(path, "wb") as f:
        f.truncate(nbytes)
    crc, left, z = 0, nbytes, bytes(1 << 20)
    while left:
        n = min(left, len(z))
        crc = zlib.crc32(z[:n], crc)
        left -= n
    return {"path": path, "bytes": nbytes, "crc32": "%08x" % crc}


def main():
    if len(sys.argv) != 6:
        print(__doc__)
        return 2
    exe, be, root, cap, outp = sys.argv[1:]
    env = dict(os.environ, SWG_ADMIT="implemented")
    srv = subprocess.Popen([exe, "--backend", be, "--allow-root", root], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                           text=True, env=env)
    log, res = [], {"backend": be}
    pa, pd = os.path.join(root, "slot_probe_ac2.raw"), os.path.join(root, "slot_probe_dep2.raw")

    def call(req):
        srv.stdin.write(json.dumps(req) + "\n")
        srv.stdin.flush()
        ln = srv.stdout.readline()
        r = loads_strict(ln) if ln.strip() else {"ok": None, "error": "no response"}
        log.append([req, r])
        return r

    def neg(r, part):
        return r.get("ok") is False and part in str(r.get("error"))

    rc = 2
    try:
        ld = call({"op": "load_m1pos", "name": "n", "capsule": cap, "as_parent": True})
        if ld.get("ok") is not True:
            raise RuntimeError("load_m1pos failed: %s" % ld)
        ngrid = {"xpn": -16.80, "ypn": 28.0, "alpn": 0.0, "xlenn": 0.01, "ylenn": 0.01, "mxn": 2, "myn": 2}
        pl = call({"op": "plan", "name": "small", "parent": "n", "ngrid": ngrid})
        if pl.get("ok") is not True:
            raise RuntimeError("plan failed: %s" % pl)
        npt, nbin = ld["mcgrd"], ld["mdc"] * ld["msc"]
        ls = {"op": "load_state", "parent": "n", "slot": 0,
              "ac2": zero_payload(pa, npt * nbin * 4), "dep2": zero_payload(pd, npt * 4)}
        s0 = call({"op": "stats"})
        r_ls1 = call(ls)
        s1 = call({"op": "stats"})
        r_ex0 = call({"op": "extract", "plan": "small", "slot": 0})
        r_sv = call({"op": "solve_m1pos", "name": "n", "extract_plan": "small"})
        r_h1 = call({"op": "handoff", "token": r_sv.get("token", "0" * 16), "digest": True})
        r_ls2 = call(ls)
        r_ex1 = call({"op": "extract", "plan": "small", "slot": 0})
        s2 = call({"op": "stats"})
        r_bad = call({"op": "solve_m1pos", "name": "n", "apply_token": r_ex1.get("token", "0" * 16),
                      "extract_plan": "small", "closed": True})
        s3 = call({"op": "stats"})
        r_ex2 = call({"op": "extract", "plan": "small", "slot": 0})
        r_h2 = call({"op": "handoff", "token": r_ex2.get("token", "0" * 16), "digest": True})
        call({"op": "shutdown"})
        srv.stdin.close()
        srv.wait(timeout=120)
        same = lambda a, b: all(a.get(k) == b.get(k) for k in ("factor", "zero", "nodata"))
        res["a_load_state_refused_slot_untouched"] = bool(
            neg(r_ls1, "owned by an m1pos case") and ctr(s0) == ctr(s1) and neg(r_ex0, "state slot empty")
            and r_sv.get("ok") is True and neg(r_ls2, "owned by an m1pos case") and r_h1.get("ok") is True
            and r_ex1.get("ok") is True and r_h2.get("ok") is True and r_h1.get("digest") == r_h2.get("digest"))
        res["b_refused_solve_keeps_published_slot"] = bool(
            r_sv.get("ok") is True and r_ex1.get("ok") is True and r_ex1.get("factor", 0) > 0
            and neg(r_bad, "BGRIDP") and ctr(s2) == ctr(s3)
            and r_ex2.get("ok") is True and same(r_ex1, r_ex2)
            and r_h1.get("ok") is True and r_h2.get("ok") is True and r_h1.get("digest") == r_h2.get("digest"))
        res["evidence"] = {"load_state": [r_ls1.get("error"), r_ls2.get("error")], "extract_before_solve": r_ex0.get("error"),
                           "stats_around_load_state": [ctr(s0), ctr(s1)], "refused_solve": r_bad.get("error"),
                           "stats_around_refused_solve": [ctr(s2), ctr(s3)],
                           "extract_before": {k: r_ex1.get(k) for k in ("ok", "factor", "zero", "nodata", "error")},
                           "extract_after": {k: r_ex2.get(k) for k in ("ok", "factor", "zero", "nodata", "error")},
                           "digest_before": r_h1.get("digest"), "digest_after": r_h2.get("digest"),
                           "solve": {k: r_sv.get(k) for k in ("ok", "iterations", "ac2_crc32", "error")}, "server_rc": srv.returncode}
        rc = 0 if res["a_load_state_refused_slot_untouched"] and res["b_refused_solve_keeps_published_slot"] else 1
    except Exception as ex:  # harness problem: reported, never a pass
        res["error"] = repr(ex)
        if srv.poll() is None:
            srv.kill()
            srv.wait()
    finally:
        for p in (pa, pd):
            if os.path.lexists(p):
                os.remove(p)
        res["rc"] = rc
        res["log_tail"] = log[-6:]
        with open(outp, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1, sort_keys=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
