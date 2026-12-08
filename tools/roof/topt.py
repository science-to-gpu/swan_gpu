#!/usr/bin/env python3
"""tools/roof/topt.py — Roofline horizon H and architectural bound (L, U) (lane m0-roof, ADR-0003/ADR-0004).

  topt.py gates --constants tests/perf/constants_<card>.json --counts tests/perf/counts_*.json
                [--measured tests/perf/measured_<card>.json] [--evidence-root DIR] --out tests/perf/gates_<card>.json
  topt.py selftest --constants ... --counts ...      mutants & fail-first regressions

Publishes TWO distinct quantities per pre-registered benchmark (ADR-0004 §1):
  1. horizon (H)    — diagnostic bound over the audited value-dependence graph, zero on-chip carry, coupled SOLMAT
                      factorization, mandatory unconditional ops only, empirical rates. NEVER a scoring gate.
  2. arch_bound     — architectural bound (L, U) of the exact-order four-sweep schedule class (L <= T* <= U), for a
                      bulk-synchronous level-scheduled (bulk_sync) and an asynchronous ready-queue (queue_async) subclass.
                      - L (lower): per level, the minimum over every legal table/recompute choice (a small LP per level,
                        certified by its dual: weak duality makes the reported value a lower bound of the LP even when the
                        floating-point simplex is inexact) of max(DRAM bytes / BW_cap, P||C_max SM bound, on-path chain);
                        level work, the largest-class mean task and the cheapest task are priced from the level's actual
                        sector bins and min/max sector size (census), never from a benchmark-wide mean.
                      - U (upper, analytical witness): per level, the makespan of a legal schedule of the level's tasks on
                        W_eff workers = min(Graham's list-scheduling bound sum/k + (1 - 1/k) max, waves ceil(n/k) * max),
                        every task priced at its LONGEST possible cost (largest sector of the level); vendor occupancy
                        (warp-granular registers, CTA/warp/shared-memory limits from the card's occupancy record).
                      - Every row stays "unscoreable" ("analytical_witness_unverified_no_trace"): there is no verifier of a
                        timed, traced witness with physical DRAM bytes yet, and no code path accepts one (B1, pass 2).
Rates are empirical microbenchmark rates of this card (fastest sampled stream etc.), not proven hardware ceilings.
No card is named here; every hardware parameter comes from the constants file.
"""
import argparse
import copy
import hashlib
import importlib.util
import inspect
import itertools
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile


def load_sibling(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(os.path.dirname(os.path.abspath(__file__)), name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rj = load_sibling("roofjson")

SCHEMA = "swg-roof-gates 4"
BATCHES = (1, 8)
COMMITTED, STRETCH, BYTES_FACTOR = 1.5, 1.2, 1.25
WIDTH_VAL_TOL = 0.15  # max allowed held-out relative prediction error
TRAIN_TAGS = {"w1", "w4", "q2", "s1", "s4"}
VAL_TAGS = {"w2", "q1", "q3", "s2"}
# Registered width (CTAs) of every width tag as a function of the card's SM count S (tools/roof/roofbench.cu bench_width).
TAG_WIDTH = {"w1": lambda S: 1, "w2": lambda S: 2, "w4": lambda S: 4, "q1": lambda S: max(1, S // 4), "q2": lambda S: max(1, S // 2),
             "q3": lambda S: max(1, (3 * S) // 4), "s1": lambda S: S, "s2": lambda S: 2 * S, "s4": lambda S: 4 * S}
PROD_PATTERN = {"fwd_rhs": "fwd_rhs_fma", "back": "back_fma_recip", "muladd": "fma", "div_num": "mul", "fwd_full": "fwd_full"}
SOURCE_RE = re.compile(r"[A-Za-z0-9_./-]+\.(ftn|ftn90|h|cu|cpp|md|py)[: ]|census|§")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
LEVEL_ROW_FIELDS = ("w_tot", "w_comp", "w_dry", "w_sordup", "w_bsbt", "bins_sordup", "bins_bsbt", "dirs_min", "dirs_max", "n_levels")
NO_VERIFIER_GAP = "analytical_witness_unverified_no_trace"
# Registered per-unit coefficient work of the coupled SOLMAT groups, independent of counts.py (H4): SORDUP sector bin
# (SPROXY swancom5.ftn:1072-1073, SORDUP 2446-2535, STRSD 3950-4038; tools/roof/roofmix.cu) and BSBT sector bin (SPROXY,
# STRSXY 2148-2193, STRSD). One SOLMAT factorisation row = one div, one mul, one add (swancom1.ftn:6418-6431).
REGISTERED_COEFF_OPS = {"sordup": {"mul": 31.0, "add": 10.0}, "bsbt": {"mul": 21.0, "add": 6.0}}
FACTOR_PER_ROW = {"mul": 1.0, "add": 1.0, "div": 1.0}


def ops_seconds(ops, cls):
    t = 0.0
    for k, n in ops.items():
        if k not in cls:
            sys.exit("topt: no measured class cost for operation '%s'" % k)
        t += n * cls[k]
    return t


def minimax_lambda(m0, a0, groups):
    """min over x in [0,1]^G of max(M(x), A(x)), M = m0 + sum (1-x) mt + x mi, A = a0 + sum x ar."""
    def inner(lam):
        v = lam * m0 + (1 - lam) * a0
        x = []
        for mt, mi, ar in groups:
            keep, rec = lam * mt, lam * mi + (1 - lam) * ar
            x.append(1.0 if rec < keep else 0.0)
            v += min(keep, rec)
        return v, x
    cand = {0.0, 1.0}
    for mt, mi, ar in groups:
        den = ar + mt - mi
        if den > 0 and 0.0 <= ar / den <= 1.0:
            cand.add(ar / den)
    best = max(cand, key=lambda l: inner(l)[0])
    return inner(best)[0], best


def minimax_vertices(m0, a0, groups):
    """Independent LP optimum by vertex enumeration."""
    n = len(groups)

    def MA(x):
        M = m0 + sum((1 - xi) * g[0] + xi * g[1] for xi, g in zip(x, groups))
        A = a0 + sum(xi * g[2] for xi, g in zip(x, groups))
        return M, A
    best, bx = float("inf"), None
    for bits in itertools.product((0.0, 1.0), repeat=n):
        M, A = MA(bits)
        if max(M, A) < best:
            best, bx = max(M, A), list(bits)
        for i in range(n):
            if bits[i] != 0.0:
                continue
            d0 = M - A
            x1 = list(bits)
            x1[i] = 1.0
            M1, A1 = MA(x1)
            d1 = M1 - A1
            if d0 * d1 < 0:
                xi = d0 / (d0 - d1)
                x1[i] = xi
                Mx, Ax = MA(x1)
                if max(Mx, Ax) < best:
                    best, bx = max(Mx, Ax), x1
    return best, bx


def solve_hoist_lp(m0, a0, groups):
    thr, _lam = minimax_lambda(m0, a0, groups)
    thr_v, x = minimax_vertices(m0, a0, groups)
    if abs(thr - thr_v) > 1e-9 * max(thr, thr_v, 1e-30):
        sys.exit("topt: the two solutions of the table/recompute programme disagree (%.6e vs %.6e)" % (thr, thr_v))
    return thr, x


_LP_CACHE = {}


def lp_minimax_box(terms):
    """t* = min over x in [0,1]^n of max_k (c_k + g_k . x) for terms [(c_k, [g_k1..g_kn])].
    Returns (lower, upper, x): lower = dual value phi(lambda) = sum lambda_k c_k + sum_j min(0, sum_k lambda_k g_kj) for the
    simplex's dual prices projected onto the unit simplex — a lower bound of t* by weak duality whatever the rounding;
    upper = max_k (c_k + g_k . x) at the primal point. Dense simplex with Bland's rule on
    max s  s.t.  s + g_k . x <= cmax - c_k,  x_j <= 1,  s, x >= 0  (origin feasible)."""
    key = tuple((c, tuple(g)) for c, g in terms)
    if key in _LP_CACHE:
        return _LP_CACHE[key]
    K = len(terms)
    n = len(terms[0][1]) if K else 0
    cs = [float(t[0]) for t in terms]
    cmax = max(cs)
    if n == 0 or all(v == 0.0 for _c, g in terms for v in g):
        res = (cmax, cmax, [0.0] * n)
        _LP_CACHE[key] = res
        return res
    scale = max([abs(c) for c in cs] + [abs(v) for _c, g in terms for v in g] + [1e-300])
    cn = [c / scale for c in cs]
    gn = [[v / scale for v in g] for _c, g in terms]
    cm = max(cn)
    nv, m = 1 + n, K + n
    width = nv + m + 1
    T = []
    for k in range(K):
        row = [1.0] + list(gn[k]) + [0.0] * m + [cm - cn[k]]
        row[nv + k] = 1.0
        T.append(row)
    for j in range(n):
        row = [0.0] * width
        row[1 + j] = 1.0
        row[nv + K + j] = 1.0
        row[-1] = 1.0
        T.append(row)
    z = [0.0] * width
    z[0] = -1.0
    basis = [nv + i for i in range(m)]
    eps = 1e-12
    for _it in range(1000):
        e = next((j for j in range(width - 1) if z[j] < -eps), None)
        if e is None:
            break
        best = None
        for i in range(m):
            a = T[i][e]
            if a > eps:
                r = T[i][-1] / a
                if best is None or r < best[0] - 1e-15 or (abs(r - best[0]) <= 1e-15 and basis[i] < basis[best[1]]):
                    best = (r, i)
        if best is None:
            sys.exit("topt: per-level LP unbounded (impossible: s is bounded) — malformed terms")
        pi = best[1]
        pr = T[pi]
        pv = pr[e]
        pr = [v / pv for v in pr]
        T[pi] = pr
        for i in range(m):
            if i != pi and T[i][e] != 0.0:
                fct = T[i][e]
                T[i] = [a - fct * b for a, b in zip(T[i], pr)]
        fct = z[e]
        z = [a - fct * b for a, b in zip(z, pr)]
        basis[pi] = e
    else:
        sys.exit("topt: per-level LP did not converge")
    x = [0.0] * n
    for i, bv in enumerate(basis):
        if 1 <= bv <= n:
            x[bv - 1] = min(1.0, max(0.0, T[i][-1]))
    lam = [max(0.0, z[nv + k]) for k in range(K)]
    sl = sum(lam)
    if sl <= 0.0:
        lam = [1.0 if k == cn.index(cm) else 0.0 for k in range(K)]
    else:
        lam = [v / sl for v in lam]

    def phi(lv):
        return sum(lv[k] * cn[k] for k in range(K)) + sum(min(0.0, sum(lv[k] * gn[k][j] for k in range(K))) for j in range(n))
    lower = phi(lam)
    for k in range(K):  # vertices of the simplex are dual-feasible too
        lower = max(lower, cn[k] + sum(min(0.0, v) for v in gn[k]))
    upper = max(cn[k] + sum(gn[k][j] * x[j] for j in range(n)) for k in range(K))
    res = (lower * scale, upper * scale, x)
    _LP_CACHE[key] = res
    return res


def path_seconds(path, lat, profile):
    t, rows = 0.0, []
    for p in path["per_task"]:
        pat, n = p["pattern"], p["count"]
        if profile == "prod":
            pat = PROD_PATTERN.get(pat, pat)
            if p.get("fold"):
                n = math.ceil(math.log2(n)) if n > 1 else n
        if pat not in lat:
            sys.exit("topt: no measured latency for pattern '%s'" % pat)
        t += n * lat[pat]
        rows.append({"pattern": pat, "count": n, "seconds": n * lat[pat]})
    return t, rows


def width_series_problems(series, fam, sms, best):
    """M6: every row must carry a registered tag exactly once, the registered width of that tag on this card, the name
    of its own measurement, and the measured best value of that name (no copied sample)."""
    probs = []
    tags = [r.get("tag") for r in series]
    for t in sorted({t for t in tags if tags.count(t) > 1}, key=str):
        probs.append("%s: duplicate tag %s" % (fam, t))
    for r in series:
        tag = r.get("tag")
        if tag not in TAG_WIDTH:
            probs.append("%s: unregistered tag %r" % (fam, tag))
            continue
        want = TAG_WIDTH[tag](sms)
        if not isinstance(r.get("ctas"), int) or isinstance(r.get("ctas"), bool) or r["ctas"] != want:
            probs.append("%s: tag %s carries %r CTAs, registered width %d" % (fam, tag, r.get("ctas"), want))
        if r.get("name") != "width.%s.%s" % (fam, tag):
            probs.append("%s: tag %s has measurement name %r" % (fam, tag, r.get("name")))
        s = r.get("s_per_unit")
        if not isinstance(s, float) or not s > 0.0 or not isinstance(r.get("rate_per_s"), float) or abs(r["rate_per_s"] * s - 1.0) > 1e-12:
            probs.append("%s: tag %s has an inconsistent time/rate pair" % (fam, tag))
        elif best is not None and best.get(r.get("name")) != s:
            probs.append("%s: tag %s value is not the measured best of %s" % (fam, tag, r.get("name")))
    return probs


def fit_width_model(const):
    """Fits portable Little's-Law width-scaling models strictly on the 5 registered training widths
    (w1, w4, q2, s1, s4) and validates strictly on the 4 independent held-out widths (w2, q1, q3, s2)
    for BOTH mem_update and mix_strict. Never fits on held-out tags; a row whose tag, width, name or value is not
    its own registered measurement is dropped (and the series fails validation). Zero card literals."""
    ws = const["derived"].get("width_scaling")
    sms = int(const["device"]["sms"])
    best = const.get("best_s_per_unit")
    bw_upd_full = const["derived"]["bw_update_coalesced_bytes_per_s"]
    mix_full_rate = 1.0 / const["derived"]["mix"]["strict_s_per_bin"]
    if not ws or not ws.get("mem_update") or not ws.get("mix_strict"):
        def fb_bw(W):
            return bw_upd_full * min(1.0, float(W) / sms)

        def fb_eff(W):
            return min(1.0, float(W) / sms)
        return fb_bw, fb_eff, {
            "validated": False,
            "reason": "no width_scaling series in constants",
            "uncertainty_rel": 0.25,
            "max_measured_width_ctas": sms,
        }

    def fit_little(series, mode, fam):
        """Fits relative-error Little's Law strictly on TRAIN_TAGS, validates strictly on VAL_TAGS.
        mode == 'mem':   rate(W) = R_inf * W / (W + W_half)  <=>  s(W) = a + b / W
        mode == 'arith': for W <= S: rate(W) = (W / S) * R_s1;
                         for W > S:  rate(W) = R_inf * (W / S) / ((W / S) + c_half), continuous at W = S."""
        probs = width_series_problems(series, fam, sms, best)
        bad_tags = {p.split()[2] for p in probs if p.split()[1] == "tag"} | {p.split()[-1] for p in probs if "duplicate tag" in p}
        by_tag = {}
        for r in series:
            if r.get("tag") in TAG_WIDTH and r.get("tag") not in bad_tags:
                by_tag[r["tag"]] = r
        train = [by_tag[t] for t in sorted(TRAIN_TAGS) if t in by_tag]
        val = [by_tag[t] for t in sorted(VAL_TAGS) if t in by_tag]
        missing_train = sorted(TRAIN_TAGS - set(by_tag))
        missing_val = sorted(VAL_TAGS - set(by_tag))
        max_w_ctas = max((int(r["ctas"]) for r in train + val), default=sms)

        if len(train) < 2:
            if mode == "mem":
                def pred(W):
                    return bw_upd_full * min(1.0, max(1.0, float(W)) / float(sms))
            else:
                def pred(W):
                    return mix_full_rate * min(1.0, max(1.0, float(W)) / float(sms))
            params = {"model": "fallback_insufficient_train_never_fit_heldout"}
        elif mode == "mem":
            s11 = sum((1.0 / r["s_per_unit"]) ** 2 for r in train)
            s12 = sum((1.0 / r["s_per_unit"]) * (1.0 / (r["ctas"] * r["s_per_unit"])) for r in train)
            s22 = sum((1.0 / (r["ctas"] * r["s_per_unit"])) ** 2 for r in train)
            b1 = sum(1.0 / r["s_per_unit"] for r in train)
            b2 = sum(1.0 / (r["ctas"] * r["s_per_unit"]) for r in train)
            det = s11 * s22 - s12 * s12
            if det > 0:
                a = (b1 * s22 - b2 * s12) / det
                b = (s11 * b2 - s12 * b1) / det
            else:
                a, b = min(r["s_per_unit"] for r in train), 0.0
            a = max(a, 1e-30)
            b = max(b, 0.0)
            r_inf = 1.0 / a
            w_half = b / a

            def pred(W):
                w = max(1.0, float(W))
                return r_inf * w / (w + w_half)
            params = {"model": "littles_law: R_inf * W / (W + W_half)", "r_inf_per_s": r_inf, "w_half_ctas": w_half}
        else:
            low = [r for r in train if r["ctas"] <= sms]
            r_1sm_samples = [r["rate_per_s"] * (sms / float(r["ctas"])) for r in low]
            r_s1 = statistics.median(r_1sm_samples) if r_1sm_samples else mix_full_rate
            hi = [r for r in train if r["ctas"] > sms]
            if hi:
                s1 = 1.0 / r_s1
                num = sum((1.0 - 1.0 / (r["ctas"] / float(sms))) * (s1 - r["s_per_unit"]) / (r["s_per_unit"] ** 2) for r in hi)
                den = sum(((1.0 - 1.0 / (r["ctas"] / float(sms))) / r["s_per_unit"]) ** 2 for r in hi)
                a_drop = max(0.0, min(0.95 * s1, num / den if den > 0 else 0.0))
                s_inf = s1 - a_drop
                r_inf = 1.0 / s_inf
                c_half = a_drop / s_inf if s_inf > 0 else 0.0
            else:
                r_inf, c_half = r_s1, 0.0

            def pred(W):
                w = max(1.0, float(W))
                if w <= sms:
                    return r_s1 * (w / float(sms))
                c = w / float(sms)
                return r_inf * c / (c + c_half) if (c + c_half) > 0 else r_s1
            params = {"model": "piecewise_sm_linear_then_occ_saturation", "r_s1_per_s": r_s1, "r_inf_per_s": r_inf, "c_half_ctas_per_sm": c_half}

        val_rows = []
        for r in val:
            pr = pred(r["ctas"])
            err = abs(pr - r["rate_per_s"]) / r["rate_per_s"]
            val_rows.append({"tag": r["tag"], "ctas": r["ctas"], "measured_rate": r["rate_per_s"], "predicted_rate": pr, "rel_error": err})
        train_rows = []
        for r in train:
            pr = pred(r["ctas"])
            err = abs(pr - r["rate_per_s"]) / r["rate_per_s"]
            train_rows.append({"tag": r["tag"], "ctas": r["ctas"], "measured_rate": r["rate_per_s"], "predicted_rate": pr, "rel_error": err})
        max_val = max((x["rel_error"] for x in val_rows), default=1.0)
        rms_val = math.sqrt(sum(x["rel_error"] ** 2 for x in val_rows) / len(val_rows)) if val_rows else 1.0
        series_valid = not probs and not missing_train and not missing_val and max_val <= WIDTH_VAL_TOL
        return pred, {
            "validated": series_valid,
            "identity_problems": probs,
            "params": params,
            "train_tags": sorted(r["tag"] for r in train),
            "heldout_tags": sorted(r["tag"] for r in val),
            "missing_train_tags": missing_train,
            "missing_heldout_tags": missing_val,
            "max_measured_width_ctas": max_w_ctas,
            "heldout_max_rel_error": max_val,
            "heldout_rms_rel_error": rms_val,
            "heldout": val_rows,
            "train": train_rows,
        }

    pred_mem, rep_mem = fit_little(ws["mem_update"], "mem", "mem_update")
    pred_arith, rep_arith = fit_little(ws["mix_strict"], "arith", "mix_strict")
    max_err = max(rep_mem["heldout_max_rel_error"], rep_arith["heldout_max_rel_error"])
    max_measured_w = min(rep_mem["max_measured_width_ctas"], rep_arith["max_measured_width_ctas"])
    unc_rel = math.sqrt(max_err ** 2 + 0.03 ** 2)  # held-out width error and the 3 % two-hold tolerance in quadrature
    validated = bool(rep_mem["validated"] and rep_arith["validated"])

    def eval_mem_bw(W):
        return pred_mem(min(float(W), float(max_measured_w)))

    def eval_arith_eff(W):
        # Relative efficiency vs all-SM full-occupancy strict mix rate (capped at 1.0, never extrapolated past s4)
        return min(1.0, pred_arith(min(float(W), float(max_measured_w))) / mix_full_rate)

    report = {
        "validated": validated,
        "required_train_tags": sorted(TRAIN_TAGS),
        "required_heldout_tags": sorted(VAL_TAGS),
        "max_measured_width_ctas": max_measured_w,
        "heldout_tolerance": WIDTH_VAL_TOL,
        "heldout_max_rel_error": max_err,
        "uncertainty_rel": unc_rel,
        "mem_update": rep_mem,
        "mix_strict": rep_arith,
    }
    return eval_mem_bw, eval_arith_eff, report


def _roundup(x, u):
    return ((x + u - 1) // u) * u


def occupancy_blocks_per_sm(dev, threads, regs, smem):
    """Resident CTAs per SM by the vendor's occupancy rules (cuda_occupancy.h, default attributes, partitioned global
    caching off): warp limit, warp-granular register allocation rounded to the register allocation unit with the
    sub-partition hardware check, CTA limit, and shared memory rounded to its allocation unit. Every granularity comes
    from the card's occupancy record (roof.py occupancy); the selftest reproduces the vendor value of every probe."""
    occ = dev.get("occupancy")
    if not isinstance(occ, dict):
        sys.exit("topt: the device record has no occupancy record (run roof.py occupancy / roof.py constants)")
    warp = int(dev["warp"])
    big = 1 << 30
    lim = {}
    if threads <= 0 or threads > int(dev["max_threads_per_block"]):
        return 0, {"threads_per_block": 0}
    warps = -(-threads // warp)
    lim["warps"] = (int(dev["max_threads_per_sm"]) // warp) // warps
    unit, subp = int(occ["reg_alloc_unit"]), int(occ["sub_partitions_per_sm"])
    rpw = _roundup(regs * warp, unit)
    per_cta, assumed = rpw * warps, rpw * _roundup(warps, subp)
    if regs > int(occ["max_regs_per_thread"]) or per_cta > int(dev["regs_per_block"]) or assumed > int(dev["regs_per_block"]):
        lim["registers"] = 0
    elif rpw > 0:
        lim["registers"] = (((int(dev["regs_per_sm"]) // subp) // rpw) * subp) // warps
    else:
        lim["registers"] = big
    lim["ctas"] = int(occ["max_blocks_per_sm"])
    alloc = _roundup(int(smem) + int(occ["reserved_smem_per_block"]), int(occ["smem_alloc_unit"]))
    # r3: default function attributes (FUNC_SHMEM_LIMIT_DEFAULT, no opt-in, as occ.cpp passes them): the per-block cap is
    # the default limit (it already includes the per-block reservation from the record). A static footprint above it is
    # unlaunchable; the opt-in limit applies only to a kernel that sets the attribute, which no witness here claims.
    cap = int(occ["smem_per_block_default_limit"])
    pref = int(occ["smem_per_sm_for_occupancy"])
    if alloc > cap:
        lim["shared_memory"] = 0
    elif alloc == 0:
        lim["shared_memory"] = big
    elif alloc <= pref:
        lim["shared_memory"] = pref // alloc
    else:
        lim["shared_memory"] = 1  # a larger carve-out than the default preference holds at least this CTA (conservative)
    return max(0, min(lim.values())), lim


def residency_of(bench, dev):
    """Resident witness CTAs per SM (vendor occupancy rules, no occupancy floor) and launchability of the footprint."""
    fp = bench["cta_footprint"]
    bs = int(fp["threads_per_cta"])
    smem_min = int(fp["smem_min_bytes"])
    smem_wit = int(fp["smem_witness_bytes"])
    regs_thr = int(fp["regs_per_thread_witness"])
    r_witness, lim_w = occupancy_blocks_per_sm(dev, bs, regs_thr, smem_wit)
    r_max_hw, _lim_m = occupancy_blocks_per_sm(dev, bs, 0, smem_min)
    return {
        "threads_per_cta": bs,
        "occupancy": r_witness,
        "r_max_hw": r_max_hw,
        "r_witness": r_witness,
        "feasible": r_witness >= 1,
        "limits_ctas_per_sm": lim_w,
        "smem_min_bytes": smem_min,
        "smem_witness_bytes": smem_wit,
        "regs_per_thread_witness": regs_thr,
        "rule": "vendor occupancy rules: warp-granular registers (allocation unit from the card's occupancy record), warps, CTAs, shared memory",
        "source": fp["source"],
    }


def dram_capacity_lower_bound_bw(d):
    """Fastest sampled DRAM stream of this card: max(BW_read, BW_write, BW_rw_coalesced, BW_copy). An EMPIRICAL rate
    (the best of the sampled kernels), not a proven hardware ceiling; (R + W) / this rate is the memory term of L."""
    by_k = d.get("bw_by_kind_bytes_per_s", {})
    bw_copy = max(by_k.get("mem.copy_coalesced64", 0.0), by_k.get("mem.copy_coalesced", 0.0))
    return max(
        d["bw_read_bytes_per_s"],
        d["bw_write_bytes_per_s"],
        d["bw_rw_coalesced_bytes_per_s"],
        bw_copy,
    )


# ---------------------------------------------------------------------------------------------------------- census units
def task_class_mode(bench):
    so, bs = int(bench.get("sordup_tasks", 0)), int(bench.get("bsbt_tasks", 0))
    return bench.get("task_class_mode", "homogeneous" if (so == 0 and bs == 0) else "mixed_sordup_bsbt")


def mode_classes(mode):
    return ["hom"] if mode == "homogeneous" else ["so", "bs"]


def item_classes(tc, mode):
    """Task classes of the cost model an item of task_class tc belongs to."""
    if mode == "homogeneous":
        return ["hom"]
    if mode == "all_bsbt":
        return {"common": ["bs"], "bsbt": ["bs"], "sordup": ["so"]}[tc]
    if mode == "mixed_sordup_bsbt":
        return {"common": ["so", "bs"], "sordup": ["so"], "bsbt": ["bs"]}[tc]
    sys.exit("topt: unknown task_class_mode %r" % mode)


def parse_level_row(row, F):
    if not isinstance(row, list) or len(row) != len(LEVEL_ROW_FIELDS) or any(not isinstance(v, int) or isinstance(v, bool) or v < 0 for v in row):
        sys.exit("topt: level_comp_width_histogram row %r is not %d non-negative integers %s" % (row, len(LEVEL_ROW_FIELDS), LEVEL_ROW_FIELDS))
    lv = dict(zip(LEVEL_ROW_FIELDS, row))
    ok = (lv["w_sordup"] + lv["w_bsbt"] == lv["w_comp"] and lv["w_comp"] + lv["w_dry"] <= lv["w_tot"] and lv["n_levels"] >= 1
          and ((lv["w_comp"] == 0 and lv["dirs_min"] == 0 and lv["dirs_max"] == 0 and lv["bins_sordup"] == 0 and lv["bins_bsbt"] == 0)
               or (lv["w_comp"] > 0 and 1 <= lv["dirs_min"] <= lv["dirs_max"]
                   and lv["w_sordup"] * F * lv["dirs_min"] <= lv["bins_sordup"] <= lv["w_sordup"] * F * lv["dirs_max"]
                   and lv["w_bsbt"] * F * lv["dirs_min"] <= lv["bins_bsbt"] <= lv["w_bsbt"] * F * lv["dirs_max"])))
    if not ok:
        sys.exit("topt: inconsistent level row %r" % (row,))
    return lv


def level_classes(lv, mode, B):
    """class -> (tasks, sector bins) of one level at batch B."""
    if mode == "homogeneous":
        return {"hom": (B * lv["w_comp"], B * (lv["bins_sordup"] + lv["bins_bsbt"]))}
    if mode == "all_bsbt":
        return {"so": (0, 0), "bs": (B * lv["w_comp"], B * (lv["bins_sordup"] + lv["bins_bsbt"]))}
    return {"so": (B * lv["w_sordup"], B * lv["bins_sordup"]), "bs": (B * lv["w_bsbt"], B * lv["bins_bsbt"])}


def census_units(ci, bench):
    """Totals per iteration (B = 1): class -> {task, bin}, plus dry / wet_point / active_point."""
    mode = task_class_mode(bench)
    if mode == "homogeneous":
        cl = {"hom": {"task": int(bench["computing_tasks"]), "bin": int(ci["sector_bins"])}}
    elif mode == "all_bsbt":
        cl = {"so": {"task": 0, "bin": 0}, "bs": {"task": int(ci["computing"]), "bin": int(ci["sector_bins"])}}
    else:
        cl = {"so": {"task": int(ci["sordup"]), "bin": int(ci["sector_bins_sordup"])},
              "bs": {"task": int(ci["bsbt"]), "bin": int(ci["sector_bins_bsbt"])}}
    return cl, {"dry": int(ci["dry"]), "wet_point": int(ci["wet_points"]), "active_point": int(ci["active_points"])}


def units_of(unit, n, bins, F):
    if unit == "task":
        return n
    if unit == "bin":
        return bins
    if unit == "row":
        return bins - F * n
    sys.exit("topt: unit %r is not a per-task unit" % unit)


def affine(items, mode, F, cost_of):
    """Per class c: cost of a task = A[c] + Bn[c] * (its sector bins); exact for items in units task / bin / row."""
    A = {c: 0.0 for c in ("hom", "so", "bs")}
    Bn = {c: 0.0 for c in ("hom", "so", "bs")}
    for it in items:
        k = float(it["per_unit"]) * cost_of(it)
        for c in item_classes(it["task_class"], mode):
            if it["unit"] == "task":
                A[c] += k
            elif it["unit"] == "bin":
                Bn[c] += k
            elif it["unit"] == "row":
                Bn[c] += k
                A[c] -= F * k
            else:
                sys.exit("topt: item %s has unit %s inside a sweep" % (it.get("key"), it["unit"]))
    return A, Bn


def makespan_upper(tasks, k):
    """Makespan of a legal schedule of independent tasks [(count, duration)] on k workers: the better of greedy list
    scheduling (Graham: sum/k + (1 - 1/k) * longest) and fixed waves of k (ceil(n/k) * longest)."""
    n = sum(c for c, _d in tasks if c > 0)
    if n == 0:
        return 0.0
    k = max(1, min(int(k), n))
    total = sum(c * d for c, d in tasks if c > 0)
    dmax = max(d for c, d in tasks if c > 0)
    return min(total / k + (1.0 - 1.0 / k) * dmax, math.ceil(n / float(k)) * dmax)


def bound_horizon(bench, B, const, profile):
    """Quantity 1 (ADR-0004 §1): horizon H. Diagnostic only, NEVER a scoring gate.
    Zero on-chip carry subtraction; coupled SOLMAT factorization; mandatory ops only; four-sweep bytes."""
    d = const["derived"]
    cls, lat = d["class_seconds_per_op"], d["latency_seconds"]
    f = d["class_model_factor"] * (1.0 / d["mix"]["fma_gain"] if profile == "prod" else 1.0)
    bw = max(d["bw_star_bytes_per_s"], dram_capacity_lower_bound_bw(d))
    bw_nom = d["bw_nominal_bytes_per_s"]

    bytes_sweep = sum(i["count"] * i["each"] for i in bench["bytes"] if i.get("role", "sweep_compulsory") == "sweep_compulsory")
    bytes_fused_unproven = sum(i.get("count_fused_unproven", i["count"]) * i["each"]
                               for i in bench["bytes"] if i.get("role", "sweep_compulsory") == "sweep_compulsory")
    m0 = B * bytes_sweep / bw
    a0 = B * f * sum(i["count"] * ops_seconds(i["each"], cls) for i in bench["ops"])
    groups = [(B * g["count"] * g["table_bytes"] / bw, B * g["count"] * g["input_bytes"] / bw, B * f * g["count"] * ops_seconds(g["ops"], cls))
              for g in bench["hoistable"]]
    _thr, x = solve_hoist_lp(m0, a0, groups)
    hoist_mem = sum((1 - xi) * g[0] + xi * g[1] for xi, g in zip(x, groups))
    t_mem = m0 + hoist_mem
    q_h = t_mem * bw
    t_mem_nominal = q_h / bw_nom
    t_arith = a0 + sum(xi * g[2] for xi, g in zip(x, groups))
    path = bench["path"]
    t_task, rows = path_seconds(path, lat, profile)
    chain, cross = path["chain_tasks"], path.get("cross_sweep_hops", 0)
    t_exit = path_seconds({"per_task": path["cross_exit_per_task"]}, lat, profile)[0] if cross else 0.0
    t_path = (chain - cross) * t_task + cross * t_exit
    terms = {"t_mem": t_mem, "t_arith": t_arith, "t_path": t_path}
    binding = max(terms, key=terms.get)
    h_s = terms[binding]

    m0_fused = B * bytes_fused_unproven / bw
    _thr_f, xf = solve_hoist_lp(m0_fused, a0, groups)
    t_mem_f = m0_fused + sum((1 - xi) * g[0] + xi * g[1] for xi, g in zip(xf, groups))
    t_arith_f = a0 + sum(xi * g[2] for xi, g in zip(xf, groups))
    return {
        "role": "diagnostic_horizon_only — NEVER a scoring gate (ADR-0004 §1)",
        "h_s": h_s,
        "binding": binding,
        "t_mem_s": t_mem,
        "t_mem_nominal_bw_s": t_mem_nominal,
        "t_arith_s": t_arith,
        "t_path_s": t_path,
        "q_bytes": q_h,
        "on_chip_carry_bytes": 0.0,
        "bandwidth_used_bytes_per_s": bw,
        "bandwidth_kind": d["bw_star_kind"],
        "hoistable_recomputed_fraction": {g["name"]: xi for g, xi in zip(bench["hoistable"], x)},
        "path": {"chain_tasks": chain, "cross_sweep_hops": cross, "seconds_per_task": t_task, "seconds_per_cross_exit": t_exit, "per_task": rows},
        "rate_caveat": "empirical microbenchmark rates (fastest sampled stream, class_seconds_per_op), not proven hardware ceilings; nominal-BW memory time also reported",
        "relaxations_unproven": [
            "ideal_upwind_L2_cache_hits (0 bytes charged for upwind reads)",
            "convergence_pass_fused_into_sweep_4 (0 separate AC2 scan bytes)",
            "stationary_dry_visits_prezeroed (0 dry re-zeroing writes)",
            "SINTGRL_ETOT_eq_0_guard_minimum (0 branch-specific positive-energy ops charged)",
            "off_path_SINTGRL_and_factorization_fully_overlapped_with_recurrence",
            "publish_before_RESCALE_on_cross_sweep_exits",
        ],
        "speculative_two_pass_relaxation": {
            "proof_status": "UNPROVEN — cross-sweep WAR/RAW on reversed X traversal not proved (ADR-0004 §1); diagnostic only",
            "h_fused_s": max(t_mem_f, t_arith_f, t_path),
            "bytes_fused_no_carry": t_mem_f * bw,
        },
    }


def bound_arch(bench, census_iter, shape, B, const, profile, width_ctx):
    """Quantity 2 (ADR-0004 §1): architectural bound (L, U) of the exact-order four-sweep schedule class plus the
    four-sweep conditional ADR comparator. No caller can supply a witness: there is no verifier that binds a finite
    timed witness and physical DRAM bytes to this row and subclass, so every row is unscoreable (B1, pass 2)."""
    d, dev = const["derived"], const["device"]
    cls, lat = d["class_seconds_per_op"], d["latency_seconds"]
    sms = int(dev["sms"])
    F = int(shape["msc"])
    f = d["class_model_factor"] * (1.0 / d["mix"]["fma_gain"] if profile == "prod" else 1.0)
    bw_cap_L = dram_capacity_lower_bound_bw(d)
    bw_star = max(d["bw_star_bytes_per_s"], bw_cap_L)
    bw_d2h = max(v for k, v in d["transfer_bytes_per_s"].items() if "d2h.pinned" in k)
    t_d2h_small = d["transfer_small_call_s"]["xfer.d2h.pinned.4k"]
    t_grid_bar = d["t_grid_barrier_s"]
    t_grid_bar_lanes = d["t_grid_barrier_lanes_s"]
    t_relay_fence = d["t_relay_task_fence_s"]
    t_sync_dev = d["t_sync_on_device_s"]
    mix_overhead = max(1.0, d["mix"].get("strict_over_sum_of_classes", 1.0))
    eval_mem_bw, eval_arith_eff, w_rep = width_ctx
    unc_rel = w_rep["uncertainty_rel"]
    max_measured_w = int(w_rep.get("max_measured_width_ctas", sms))
    mode = task_class_mode(bench)
    classes = mode_classes(mode)
    cu, other_units = census_units(census_iter, bench)

    # ---- aggregate quantities (queue L, Q, convergence, ADR comparator)
    def role_sum(role, direction=None):
        return sum(i["count"] * i["each"] for i in bench["bytes"] if i.get("role") == role and (direction is None or i.get("direction") == direction))
    sweep_read, sweep_write = role_sum("sweep_compulsory", "read"), role_sum("sweep_compulsory", "write")
    dry_write = role_sum("dry_write")
    conv_read, conv_write = role_sum("convergence_pass", "read"), role_sum("convergence_pass", "write")
    m0_sweeps = B * (sweep_read + sweep_write + dry_write) / bw_cap_L
    a0_sweeps = B * f * sum(i["count"] * ops_seconds(i["each"], cls) for i in bench["ops"])
    groups = [(B * g["count"] * g["table_bytes"] / bw_cap_L, B * g["count"] * g["input_bytes"] / bw_cap_L,
               B * f * g["count"] * ops_seconds(g["ops"], cls)) for g in bench["hoistable"]]
    _thr, x_agg = solve_hoist_lp(m0_sweeps, a0_sweeps, groups)
    hoist_read_bytes = sum((1 - xi) * g["count"] * g["table_bytes"] + xi * g["count"] * g["input_bytes"] for xi, g in zip(x_agg, bench["hoistable"]))
    hoist_arith_s = sum(xi * gg[2] for xi, gg in zip(x_agg, groups))
    q_sweeps_b1 = sweep_read + sweep_write + dry_write + hoist_read_bytes
    q_conv_b1 = conv_read + conv_write
    q_arch = B * (q_sweeps_b1 + q_conv_b1)
    t_sweeps_mem_L = m0_sweeps + B * hoist_read_bytes / bw_cap_L
    t_sweeps_arith_L = a0_sweeps + hoist_arith_s
    t_conv_mem_L = B * q_conv_b1 / bw_cap_L
    t_conv_arith_L = B * f * sum(i["count"] * ops_seconds(i["each"], cls) for i in bench.get("ops_convergence", []))
    d2h_min_b = B * bench.get("d2h_convergence_bytes_device_reduced", 0)
    d2h_ref_b = B * bench.get("d2h_convergence_bytes_reference", 0)
    t_d2h_L = (d2h_min_b / bw_d2h) if d2h_min_b > 0 else 0.0
    t_conv_L = (max(t_conv_mem_L, t_conv_arith_L) + t_grid_bar + t_d2h_L) if (q_conv_b1 > 0 or t_conv_arith_L > 0) else 0.0

    path = bench["path"]
    t_task_path, _ = path_seconds(path, lat, profile)
    t_serial_extra, _ = path_seconds({"per_task": bench.get("serial_extra_per_task", [])}, lat, profile)
    chain_sum = path.get("chain_tasks_sum_of_sweeps", path["chain_tasks"])
    levels = path["levels"]

    # ---- per-class affine task costs (device-seconds with every SM busy, and bytes)
    def op_cost(it):
        return f * ops_seconds(it["each"], cls)

    def byte_cost(it):
        return float(it["each"])
    A_L, Bn_L = affine(bench["ops"], mode, F, op_cost)
    A_br, Bn_br = affine(bench.get("ops_branch_witness", []), mode, F, op_cost)
    A_b, Bn_b = affine([i for i in bench["bytes"] if i.get("role") == "sweep_compulsory"], mode, F, byte_cost)
    dry_b = sum(float(i["per_unit"]) * i["each"] for i in bench["bytes"] if i.get("role") == "dry_write")
    fp = bench["cta_footprint"]
    A_up = {c: 0.0 for c in ("hom", "so", "bs")}
    Bn_up = {c: 0.0 for c in ("hom", "so", "bs")}
    for tc, v in fp.get("upwind_read_bytes", {}).items():
        for c in item_classes(tc, mode):
            A_up[c] += float(v["task"])
            Bn_up[c] += float(v["bin"])
    desc_b = fp.get("task_desc_compact_bytes", fp.get("task_desc_bytes", 32))
    hvars = []  # one LP variable per (hoistable group, task class)
    for g in bench["hoistable"]:
        coupled = bool(g.get("coupled_factorization"))
        rec_unit = f * ops_seconds(g["coeff_ops"] if coupled else g["ops"], cls)
        rec_row = f * ops_seconds(g["factor_ops_per_row"], cls) if coupled else 0.0
        for c in item_classes(g["task_class"], mode):
            hvars.append({"c": c, "unit": g["unit"], "per_unit": float(g["per_unit"]), "t": float(g["table_bytes"]),
                          "i": float(g["input_bytes"]), "rec_unit": rec_unit, "rec_row": rec_row, "coupled": coupled})

    # ---- residency, worker cap
    res = residency_of(bench, dev)
    r_wit = res["r_witness"]
    w_cap_wit = r_wit * sms
    w_eff_cap = min(w_cap_wit, max_measured_w) if res["feasible"] else 0
    w_hist = census_iter["level_width_histogram"]
    rows = [parse_level_row(r, F) for r in census_iter["level_comp_width_histogram"]]
    levels_lt_sms = sum(n for w, n in w_hist if B * w < sms)

    # ---- Subclass A lower certificate: per level, min over legal table/recompute choices of the level's bound
    l_bulk_work, lp_gap, l_bulk_mem_sum, l_bulk_arith_sum = 0.0, 0.0, 0.0, 0.0
    for lv in rows:
        cl = level_classes(lv, mode, B)
        n_comp, n_dry, nlev = B * lv["w_comp"], B * lv["w_dry"], lv["n_levels"]
        present = [c for c in classes if cl[c][0] > 0]
        cost = {c: A_L[c] * cl[c][0] + Bn_L[c] * cl[c][1] for c in classes}
        base_bytes = sum(A_b[c] * cl[c][0] + Bn_b[c] * cl[c][1] for c in classes) + n_dry * dry_b
        vs = []
        for v in hvars:
            n_c, bins_c = cl[v["c"]]
            U = v["per_unit"] * units_of(v["unit"], n_c, bins_c, F)
            R = (bins_c - F * n_c) if v["coupled"] else 0
            if U > 0:
                vs.append((v, U, U * v["rec_unit"] + R * v["rec_row"]))
        terms = [((base_bytes + sum(U * v["t"] for v, U, _r in vs)) / bw_cap_L, [U * (v["i"] - v["t"]) / bw_cap_L for v, U, _r in vs]),
                 (sum(cost.values()), [r for _v, _U, r in vs])]
        const_terms = []
        if present:
            for c in present:
                terms.append((sms * cost[c] / cl[c][0], [sms * r / cl[c][0] if v["c"] == c else 0.0 for v, _U, r in vs]))
            min_task = min(A_L[c] + Bn_L[c] * F * lv["dirs_min"] for c in present)
            const_terms += [sms * min_task * math.ceil(n_comp / float(sms)), t_task_path]
        if const_terms:
            terms.append((max(const_terms), [0.0] * len(vs)))
        lo, up, _x = lp_minimax_box(terms)
        lp_gap = max(lp_gap, (up - lo) / max(up, 1e-300))
        l_bulk_work += nlev * lo
        l_bulk_mem_sum += nlev * terms[0][0]
        l_bulk_arith_sum += nlev * terms[1][0]
    l_bulk_bar = levels * t_grid_bar
    l_bulk_sync = l_bulk_work + l_bulk_bar + t_conv_L

    # ---- Subclass B lower certificate (aggregate resources, 4 sweep-end synchronisations)
    t_queue_path_L = chain_sum * t_task_path + 4.0 * t_grid_bar
    l_queue = max(t_sweeps_mem_L, t_sweeps_arith_L, t_queue_path_L) + t_conv_L
    l_cert = min(l_queue, l_bulk_sync)

    # ---- Witness schedules (analytical): every task at its longest possible cost, legal per-level makespan
    def witness(policy):
        rec = policy == "recompute"
        tot_bulk = tot_queue = 0.0
        comp_parts = {"levels_bulk": 0.0, "levels_queue": 0.0}
        for lv in rows:
            cl = level_classes(lv, mode, B)
            n_tot, n_comp, n_dry, nlev = B * lv["w_tot"], B * lv["w_comp"], B * lv["w_dry"], lv["n_levels"]
            if n_tot == 0:
                continue
            k = min(n_tot, w_eff_cap)
            bw_k, eff_k = eval_mem_bw(k), eval_arith_eff(k)
            bins_t = F * lv["dirs_max"]
            tasks_b, tasks_q = [], []
            for c in classes:
                n_c = cl[c][0]
                if n_c <= 0:
                    continue
                by = A_b[c] + Bn_b[c] * bins_t + A_up[c] + Bn_up[c] * bins_t + desc_b
                ar = A_L[c] + Bn_L[c] * bins_t + A_br[c] + Bn_br[c] * bins_t
                for v in hvars:
                    if v["c"] != c:
                        continue
                    u = v["per_unit"] * units_of(v["unit"], 1, bins_t, F)
                    if rec:
                        by += u * v["i"]
                        ar += u * v["rec_unit"] + ((bins_t - F) * v["rec_row"] if v["coupled"] else 0.0)
                    else:
                        by += u * v["t"]
                dur = by * k / bw_k + ar * mix_overhead * k / eff_k + t_task_path + t_serial_extra
                tasks_b.append((n_c, dur))
                tasks_q.append((n_c, dur + t_relay_fence))
            other = [(n_dry, (dry_b + desc_b) * k / bw_k), (n_tot - n_comp - n_dry, desc_b * k / bw_k)]
            cb = makespan_upper(tasks_b + other, k)
            cq = makespan_upper(tasks_q + other, k)
            tot_bulk += nlev * (cb + t_grid_bar_lanes)
            tot_queue += nlev * cq
            comp_parts["levels_bulk"] += nlev * cb
            comp_parts["levels_queue"] += nlev * cq
        return tot_bulk, tot_queue + 4.0 * t_grid_bar_lanes, comp_parts

    if not res["feasible"]:
        u_bulk_sync = u_queue = u_cert = None
        u_bulk_nom = u_queue_nom = None
        t_conv_u = t_d2h_u = None
        best_witness_class, best_policy, wparts = None, None, {}
    else:
        if q_conv_b1 > 0 or t_conv_arith_L > 0:
            w_conv_eff = min(max(1, B * census_iter["active_points"]), w_eff_cap)
            t_conv_u = ((B * q_conv_b1) / eval_mem_bw(w_conv_eff)
                        + (t_conv_arith_L * mix_overhead) / max(1e-6, eval_arith_eff(w_conv_eff)) + t_grid_bar_lanes)
            t_d2h_u = t_d2h_small + (d2h_ref_b / bw_d2h) if d2h_ref_b > 0 else 0.0
        else:
            t_conv_u, t_d2h_u = 0.0, 0.0
        cands = {}
        for pol in ("table", "recompute"):
            wb, wq, parts = witness(pol)
            cands[pol] = ((wb + t_conv_u + t_d2h_u), (wq + t_conv_u + t_d2h_u), parts)
        best_policy = min(cands, key=lambda p: min(cands[p][0], cands[p][1]))
        u_bulk_nom = min(v[0] for v in cands.values())
        u_queue_nom = min(v[1] for v in cands.values())
        u_bulk_sync = u_bulk_nom * (1.0 + unc_rel)
        u_queue = u_queue_nom * (1.0 + unc_rel)
        u_cert = min(u_queue, u_bulk_sync)
        best_witness_class = "queue_async" if u_queue <= u_bulk_sync else "bulk_sync"
        wparts = {pol: {"bulk_sync_nominal_s": v[0], "queue_async_nominal_s": v[1], **v[2]} for pol, v in cands.items()}

    # ---- witness bytes (uncached upwind reads, compact task descriptors)
    q_upwind_uncached = B * sum(A_up[c] * cu[c]["task"] + Bn_up[c] * cu[c]["bin"] for c in classes)
    q_desc = B * census_iter["tasks"] * desc_b
    q_witness = q_arch + q_upwind_uncached + q_desc

    # ---- Scoreability: no verifier of a timed, traced witness exists -> unscoreable, always
    gap_terms = []
    if bench["status"] == "provisional":
        gap_terms.append("provisional_source_estimates_unported")
    if not res["feasible"]:
        gap_terms.append("witness_infeasible_residency")
    gap_terms.append(NO_VERIFIER_GAP)
    cert_ok = (u_cert is not None) and math.isfinite(u_cert) and (l_cert <= u_cert * (1.0 + 1e-12))
    if u_cert is not None:
        if not cert_ok:
            gap_terms.append("invalid_certificate_L_gt_U")
        if u_cert > COMMITTED * l_cert:
            gap_terms.append("witness_time_exceeds_1.5xL (U/L = %.2f > %.2f)" % (u_cert / l_cert, COMMITTED))
    if q_arch > 0 and q_witness > BYTES_FACTOR * q_arch:
        gap_terms.append("witness_bytes_exceed_1.25xQ (Q_witness/Q = %.2f > %.2f; unproven L2 upwind reuse)" % (q_witness / q_arch, BYTES_FACTOR))
    if not w_rep["validated"]:
        gap_terms.append("width_validation_failed (max_rel_err = %.3f > %.2f)" % (w_rep.get("heldout_max_rel_error", 1.0), WIDTH_VAL_TOL))
    scoreable = False  # B1: no code path may mark a row scoreable until a witness verifier exists
    status = "unscoreable"

    t_mem_adr_sweep_only = B * (sweep_read + sweep_write + hoist_read_bytes) / bw_star
    t_adr_four_sweep = max(t_mem_adr_sweep_only, t_sweeps_arith_L) + levels * t_sync_dev
    t_adr_full_it = max(B * (q_sweeps_b1 + q_conv_b1) / bw_star, t_sweeps_arith_L + t_conv_arith_L) + levels * t_sync_dev
    valid_rs = sorted(r for r in {1, 2, 4, r_wit, res["r_max_hw"]} if r > 0)
    return {
        "status": status,
        "scoreable": scoreable,
        "gap_terms": gap_terms,
        "schedule_class": "four_sweep_exact_order",
        "l_s": l_cert,
        "u_s": u_cert,
        "u_over_l": (u_cert / l_cert) if (u_cert is not None and l_cert > 0) else None,
        "certificate_valid_L_le_U": cert_ok,
        "best_witness_subclass": best_witness_class,
        "best_witness_policy": best_policy,
        "bw_capacity_L_bytes_per_s": bw_cap_L,
        "bw_capacity_L_note": "fastest sampled DRAM stream of this card (empirical rate, not a proven hardware ceiling)",
        "q_compulsory_bytes": q_arch,
        "q_witness_bytes": q_witness,
        "q_witness_over_q": (q_witness / q_arch) if q_arch > 0 else None,
        "witness_fits_1p5xL": (u_cert is not None) and (u_cert <= COMMITTED * l_cert),
        "witness_fits_1p25xQ": (q_arch == 0) or (q_witness <= BYTES_FACTOR * q_arch),
        "witness_trace_verified": False,
        "uncertainty_rel": unc_rel,
        "gate_committed_s": None,
        "gate_stretch_s": None,
        "bytes_gate": None,
        "bytes_breakdown_b1": {
            "sweep_compulsory_read": sweep_read,
            "sweep_compulsory_write": sweep_write,
            "hoistable_read": hoist_read_bytes,
            "dry_write": dry_write,
            "convergence_read": conv_read,
            "convergence_write": conv_write,
            "upwind_uncached_witness": q_upwind_uncached / B,
            "task_descriptors_witness": census_iter["tasks"] * desc_b,
        },
        "width_and_residency": {
            "sms": sms,
            "levels_total": levels,
            "levels_lt_sms": levels_lt_sms,
            "resident_workers_ctas": w_cap_wit,
            "max_measured_width_ctas": max_measured_w,
            "effective_worker_cap_ctas": w_eff_cap,
            "waves_by_ctas_per_sm": {str(r): sum(math.ceil(B * w / float(r * sms)) * n for w, n in w_hist) for r in valid_rs},
            "residency": res,
        },
        "subclasses": {
            "bulk_sync": {
                "l_s": l_bulk_sync,
                "u_s": u_bulk_sync,
                "u_nominal_s": u_bulk_nom,
                "l_rule": "sum over levels of the per-level LP min over table/recompute choices of max(bytes/BW_cap, level work, "
                          "class-mean task, cheapest task * ceil(n/S), on-path chain) + level barriers + convergence",
                "l_components_s": {"levels": l_bulk_work, "mem_at_all_table": l_bulk_mem_sum, "work_at_all_table": l_bulk_arith_sum,
                                   "barriers": l_bulk_bar, "convergence": t_conv_L, "lp_max_rel_gap": lp_gap},
                "u_components_s": {"convergence": t_conv_u, "d2h": t_d2h_u, "barrier_per_level": t_grid_bar_lanes, "by_policy": wparts},
            },
            "queue_async": {
                "l_s": l_queue,
                "u_s": u_queue,
                "u_nominal_s": u_queue_nom,
                "schedule_model": "level-respecting per-level list/wave schedule on W_eff workers, fenced publication per computing task",
                "l_components_s": {"sweeps_mem": t_sweeps_mem_L, "sweeps_arith": t_sweeps_arith_L,
                                   "sweeps_path_plus_4bars": t_queue_path_L, "convergence": t_conv_L},
                "u_components_s": {"convergence": t_conv_u, "d2h": t_d2h_u, "sweep_barriers": 4.0 * t_grid_bar_lanes, "by_policy": wparts},
            },
        },
        "adr_four_sweep_comparator": {
            "note": "informational four-sweep ADR-0003 comparator (ADR-0004 §1); not a frozen scoring gate",
            "levels": levels,
            "t_sync_star_s": t_sync_dev,
            "t_base_sweep_only_s": t_adr_four_sweep,
            "t_1p5x_sweep_only_s": COMMITTED * t_adr_four_sweep,
            "t_base_full_it_s": t_adr_full_it,
            "t_1p5x_full_it_s": COMMITTED * t_adr_full_it,
        },
    }


# --------------------------------------------------------------------------------------- independent expected item tables
def _spec(tc, unit, per_unit, each, **kw):
    d = {"task_class": tc, "unit": unit, "per_unit": per_unit, "each": each}
    d.update(kw)
    return d


def expected_items(name, bench, ci, shape, case_opts):
    """H5: the complete required item vector of every pinned benchmark, derived here independently of counts.py from the
    census and the Fortran source lines. Returns (expected, extras_allowed_prefix)."""
    D, F, N = int(shape["mdc"]), int(shape["msc"]), int(shape["bins"])
    if name == "probe":
        return {
            "bytes": {"probe_own_read": _spec("common", "task", 1, 4 * N, direction="read", role="sweep_compulsory"),
                      "probe_own_write": _spec("common", "task", 1, 4 * N, direction="write", role="sweep_compulsory"),
                      "probe_dry_write": _spec("common", "dry", 1, 4 * N, direction="write", role="dry_write")},
            "ops": {"probe_phase1": _spec("common", "task", N, {"mul": 4, "add": 2, "div": 1}),        # src/core/probe.h:71-78
                    "probe_phase2": _spec("common", "task", N, {"add": 2}),                           # probe.h:82-89
                    "probe_phase3": _spec("common", "task", N, {"mul": 1, "add": 1}),                 # probe.h:91-97
                    "probe_task_factors": _spec("common", "task", 1, {"div": 2, "sqrt": 1, "mul": 2})},
            "ops_branch_witness": {}, "ops_convergence": {}, "hoistable": {},
        }, None
    if name not in ("transport", "transport_bsbt", "full_physics"):
        return None, None
    full = name == "full_physics"
    all_bsbt = (name == "transport_bsbt") or (full and int(case_opts["PROPSC"]) == 1)
    live = full
    isurf = int(case_opts["ISURF"]) if full else 0
    kspher = int(case_opts["KSPHER"])
    ops = {
        "sintgrl_dir_sum": _spec("common", "task", N - F, {"add": 1}),                        # swancom1.ftn:5803
        "sintgrl_etot": _spec("common", "task", F, {"mul": 2, "add": 1}),                     # swancom1.ftn:5803-5805
        "sintgrl_tail": _spec("common", "task", 1, {"mul": 1, "add": 1, "div": 1}),           # swancom1.ftn:5809
        "sordup_rhs": _spec("sordup", "bin", 1, {"mul": 4, "add": 3}),                        # swancom5.ftn:2446-2535
        "bsbt_rhs": _spec("bsbt", "bin", 1, {"mul": 4, "add": 3} if kspher == 0 else {"mul": 6, "add": 3, "div": 2}),  # swancom5.ftn:2151-2169
        "strsd_adds": _spec("common", "bin", 1, {"add": 2}),                                  # swancom5.ftn:3950-4038
        "strsd_products": _spec("common", "task", F, {"mul": 2}),
        "solmat_forward_rhs": _spec("common", "row", 1, {"mul": 1, "add": 1}),                # swancom1.ftn:6418-6431
        "solmat_last_pivot": _spec("common", "task", F, {"div": 1}),                          # swancom1.ftn:6440-6445
        "solmat_back": _spec("common", "row", 1, {"mul": 1, "add": 1, "div": 1}),             # swancom1.ftn:6450-6465
        "rescale_folds": _spec("common", "bin", 1, {"add": 2}),                               # swancom1.ftn:8289-8326
    }
    if isurf >= 1:
        ops["sintgrl_emax"] = _spec("common", "task", 1, {"mul": 3})                          # swancom1.ftn:5813 (used 5817-5827)
    if live:
        ops["solmat_factor_live"] = _spec("common", "row", 1, dict(FACTOR_PER_ROW))
    sec = int(ci["sector_bins"])
    comp = int(ci["computing"])
    hoist = {
        "hoist_mask": _spec("common", "task", 1, None, ops={"mul": 6 * D, "add": 2 * D}, table_bytes=8, input_bytes=0),
        "hoist_refraction": _spec("common", "task", F, None, ops={"mul": 8, "add": 4, "div": 6}, table_bytes=12, input_bytes=4),
    }
    cgo_in = 4.0 * comp * F / sec if sec > 0 else 0.0
    so_bins = 0 if all_bsbt else int(ci["sector_bins_sordup"])
    bs_bins = sec if all_bsbt else int(ci["sector_bins_bsbt"])
    for tc, nb in (("sordup", so_bins), ("bsbt", bs_bins)):
        if nb > 0:
            hoist["hoist_coeff_" + tc] = _spec(tc, "bin", 1, None, coeff_ops=dict(REGISTERED_COEFF_OPS[tc]), table_bytes=28, input_bytes=cgo_in,
                                               coupled_factorization=not live)
    exp = {
        "ops": ops,
        "ops_branch_witness": {
            "sintgrl_moments": _spec("common", "task", F, {"mul": 6, "add": 10, "div": 5}),     # swancom1.ftn:5831-5863
            "sintgrl_params": _spec("common", "task", 1, {"mul": 16, "add": 5, "div": 10, "sqrt": 5, "tanh": 1}),  # 5866-5898
        },
        "ops_convergence": {
            "insac_moments": _spec("common", "wet_point", N, {"mul": 2, "add": 2}),             # swancom1.ftn:5085-5092
            "insac_point": _spec("common", "wet_point", 1, {"mul": 5, "div": 1, "sqrt": 1}),    # swancom1.ftn:5093-5105
        },
        "bytes": {
            "own_read": _spec("common", "task", 1, 4 * N, direction="read", role="sweep_compulsory"),
            "sector_write": _spec("common", "bin", 1, 4, direction="write", role="sweep_compulsory"),
            "compda_write": _spec("common", "task", 1, 6 * 4, direction="write", role="sweep_compulsory"),
            "dry_write": _spec("common", "dry", 1, 4 * N + 4, direction="write", role="dry_write"),
            "conv_read": _spec("common", "wet_point", 1, 4 * N, direction="read", role="convergence_pass"),
            "conv_write": _spec("common", "active_point", 1, 2 * 4, direction="write", role="convergence_pass"),
        },
        "hoistable": hoist,
    }
    return exp, ("fp_" if full else None)


def _feq(a, b):
    if isinstance(a, dict) or isinstance(b, dict):
        return isinstance(a, dict) and isinstance(b, dict) and set(a) == set(b) and all(_feq(a[k], b[k]) for k in a)
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) <= 1e-12 * max(abs(a), abs(b), 1e-300)
    return a == b


def check_counts(counts):
    """Structural verification of the committed counts: sources, census level rows, unit identities of every item,
    complete expected item vectors (H5), exact SOLMAT coupling (H4), strictly positive table bytes.
    Returns (unsourced, invalid)."""
    unsourced, bad = [], []
    for c in counts:
        ci = c["census"]["iteration"]
        F = int(c["shape"]["msc"])
        rows = [parse_level_row(r, F) for r in ci["level_comp_width_histogram"]]
        sums = {k: sum(r[k] * r["n_levels"] for r in rows) for k in LEVEL_ROW_FIELDS if k != "n_levels"}
        for k, ck in (("w_tot", "tasks"), ("w_comp", "computing"), ("w_dry", "dry"), ("w_sordup", "sordup"), ("w_bsbt", "bsbt"),
                      ("bins_sordup", "sector_bins_sordup"), ("bins_bsbt", "sector_bins_bsbt")):
            if sums[k] != ci[ck]:
                bad.append("%s: level rows sum %s = %d != census %s = %d" % (c["case"], k, sums[k], ck, ci[ck]))
        if sum(r["n_levels"] for r in rows) != ci["levels"]:
            bad.append("%s: level rows count %d levels, census %d" % (c["case"], sum(r["n_levels"] for r in rows), ci["levels"]))
        if any(r["w_comp"] > 0 and (r["dirs_min"] < ci["sector_dirs_min"] or r["dirs_max"] > ci["sector_dirs_max"]) for r in rows):
            bad.append("%s: a level's sector size lies outside the census range" % c["case"])
        for name, bench in c["benchmarks"].items():
            tag = "%s/%s" % (c["case"], name)
            mode = task_class_mode(bench)
            cu, ou = census_units(ci, bench)
            for group in ("bytes", "ops", "ops_branch_witness", "ops_convergence", "hoistable"):
                for i in bench.get(group, []):
                    if not SOURCE_RE.search(i.get("source", "")):
                        unsourced.append("%s: %s" % (tag, i["name"]))
                    # unit identity: count == per_unit x census units of the item's classes
                    u = i.get("unit")
                    if u in ("task", "bin", "row"):
                        tot = sum(units_of(u, cu[k]["task"], cu[k]["bin"], F) for k in item_classes(i.get("task_class", "?"), mode)) \
                            if i.get("task_class") in ("common", "sordup", "bsbt") else None
                    else:
                        tot = ou.get(u)
                    if tot is None or not isinstance(i.get("per_unit"), (int, float)) or not _feq(float(i["count"]), float(i["per_unit"]) * tot):
                        bad.append("%s: %s item %s count %s != per_unit %s x census %s units" % (tag, group, i.get("key"), i.get("count"),
                                                                                                i.get("per_unit"), u))
            if not SOURCE_RE.search(bench["path"].get("source", "")):
                unsourced.append("%s: path" % tag)
            for g in bench["hoistable"]:
                if not g["table_bytes"] > 0:
                    bad.append("%s: non-positive table_bytes (%s) in hoistable group '%s'" % (tag, g["table_bytes"], g["name"]))
                if g["input_bytes"] < 0:
                    bad.append("%s: negative input_bytes (%s) in hoistable group '%s'" % (tag, g["input_bytes"], g["name"]))
            # H4: exact SOLMAT factor coupling
            live = [i for i in bench.get("ops", []) if i.get("key") == "solmat_factor_live"]
            for g in bench["hoistable"]:
                if not g.get("key", "").startswith("hoist_coeff_"):
                    continue
                tc = g["task_class"]
                k = item_classes(tc, mode)[0]
                rows_c = cu[k]["bin"] - F * cu[k]["task"]
                want_coeff = REGISTERED_COEFF_OPS[tc]
                if g.get("coeff_ops") != want_coeff:
                    bad.append("%s: %s coefficient work %s != registered %s" % (tag, tc, g.get("coeff_ops"), want_coeff))
                if g.get("coupled_factorization"):
                    if live:
                        bad.append("%s: %s group coupled although the factorisation is live" % (tag, tc))
                    if g.get("factor_ops_per_row") != FACTOR_PER_ROW:
                        bad.append("%s: %s factor work per row %s != %s" % (tag, tc, g.get("factor_ops_per_row"), FACTOR_PER_ROW))
                    if g.get("factor_rows") != rows_c:
                        bad.append("%s: %s factor rows %s != census rows %d" % (tag, tc, g.get("factor_rows"), rows_c))
                    want_ops = {o: want_coeff.get(o, 0.0) + FACTOR_PER_ROW.get(o, 0.0) * rows_c / float(g["count"]) for o in set(want_coeff) | set(FACTOR_PER_ROW)}
                else:
                    if not live:
                        bad.append("%s: %s group uncoupled without a live factorisation item" % (tag, tc))
                    if g.get("factor_rows") != 0 or g.get("factor_ops_per_row"):
                        bad.append("%s: %s uncoupled group carries factor work" % (tag, tc))
                    want_ops = dict(want_coeff)
                if not _feq(g.get("ops"), want_ops):
                    bad.append("%s: %s group ops %s != coefficient + exact factor work %s" % (tag, tc, g.get("ops"), want_ops))
            has_solve = any(i.get("key") == "solmat_back" for i in bench.get("ops", []))
            if has_solve and not live:
                for tc, k in (("sordup", "so"), ("bsbt", "bs")):
                    if k in cu and cu[k]["bin"] - F * cu[k]["task"] > 0 and not any(g.get("key") == "hoist_coeff_" + tc and g.get("coupled_factorization")
                                                                                    for g in bench["hoistable"]):
                        bad.append("%s: missing coupled SOLMAT group for %s" % (tag, tc))
            # H5: complete expected item vector
            exp, extra_prefix = expected_items(name, bench, ci, c["shape"], c["options"])
            if exp is None:
                bad.append("%s: no registered expected item table for benchmark %s" % (tag, name))
                continue
            for group, want in exp.items():
                have = {}
                for i in bench.get(group, []):
                    if i.get("key") in have:
                        bad.append("%s: duplicate item key %s in %s" % (tag, i.get("key"), group))
                    have[i.get("key")] = i
                for key, spec in want.items():
                    if key not in have:
                        bad.append("%s: required %s item %s missing" % (tag, group, key))
                        continue
                    it = have[key]
                    for fld, val in spec.items():
                        if val is None:
                            continue
                        if not _feq(it.get(fld), val):
                            bad.append("%s: %s item %s field %s = %r, required %r" % (tag, group, key, fld, it.get(fld), val))
                for key in have:
                    if key not in want and not (extra_prefix and isinstance(key, str) and key.startswith(extra_prefix)):
                        bad.append("%s: unregistered %s item %s" % (tag, group, key))
    return unsourced, bad


# ------------------------------------------------------------------------------------------------------- measured evidence
def match_measured(measured, case, benchmark, batch, effective_options):
    """Matches measurements strictly on (case, benchmark, batch, effective_options)."""
    return [m for m in measured
            if m.get("case") == case and m.get("benchmark") == benchmark and m.get("batch") == batch and m.get("effective_options") == effective_options]


# r3 (M7 binding): the value at the pointer must be the one of the row's registered case, benchmark, batch, commit, arm,
# statistic and unit. Two artifact schemas are known; any other schema is rejected (fail closed).
#   single  (m0-core timing.json): top-level commit/dirty/case; /B<b>/wall_per_iteration_steady_ms/<stat>, sibling n
#   paired  (m1a paired timing):   control_commit/candidate_commit/deck/pairs/force_iterations; /B<b>/<ctrl|cand>_ms_per_iter_<stat>
# Paired decks are derived decks of a registered case; the map names the case and benchmark each deck measures.
PAIRED_DECK_IDENTITY = {"m1a_harin_sordup": ("haringvliet01", "transport")}
UNIT_SECONDS = {"s": 1.0, "ms": 1e-3, "us": 1e-6, "ns": 1e-9}
_PTR_SINGLE = re.compile(r"^/B([1-9][0-9]*)/wall_per_iteration_steady_(s|ms|us|ns)/(min|median|max)$")
_PTR_PAIRED = re.compile(r"^/B([1-9][0-9]*)/(ctrl|cand)_(s|ms|us|ns)_per_iter_(min|median|max)$")
_STAT_SINGLE = re.compile(r"^(min|median|max) of ([1-9][0-9]*) steady iterations$")
_STAT_PAIRED = re.compile(r"^(min|median|max) of ([1-9][0-9]*) paired runs x ([1-9][0-9]*) forced iterations$")
_HEXPFX = re.compile(r"^[0-9a-f]{7,40}$")


def _commit_matches(cited, full):
    return isinstance(cited, str) and bool(_HEXPFX.match(cited)) and isinstance(full, str) and full.lower().startswith(cited)


def bind_measurement(m, doc, ptr, unit, path):
    """r3: problems if the pointer/unit do not belong to the row's batch, case, benchmark, commit, arm and statistic."""
    probs = []
    batch, stat = m.get("batch"), m.get("statistic")
    if type(batch) is not int or batch < 1:
        return ["batch %r is not a positive integer" % (batch,)]
    if not isinstance(doc, dict):
        return ["artifact %s: unrecognised schema (not an object), binding refused" % path]
    is_paired = "control_commit" in doc or "candidate_commit" in doc
    is_single = "commit" in doc
    if is_paired == is_single:
        return ["artifact %s: unrecognised schema (single=%s paired=%s), binding refused" % (path, is_single, is_paired)]
    if is_single:
        mp, ms = _PTR_SINGLE.match(ptr), _STAT_SINGLE.match(stat) if isinstance(stat, str) else None
        if not mp:
            return ["pointer %s is not /B<batch>/wall_per_iteration_steady_<unit>/<stat> of the single-commit schema" % ptr]
        b_ptr, u_tok, s_tok = int(mp.group(1)), mp.group(2), mp.group(3)
        blk = doc.get("B%d" % batch)
        if not _commit_matches(m.get("commit"), doc.get("commit")):
            probs.append("commit %r is not a prefix of the artifact commit %r" % (m.get("commit"), doc.get("commit")))
        if doc.get("dirty") is not False:
            probs.append("artifact dirty=%r (must be false)" % (doc.get("dirty"),))
        case_tok = doc.get("case").split()[0] if isinstance(doc.get("case"), str) and doc.get("case").split() else None
        if case_tok != m.get("case"):
            probs.append("artifact case %r is not the row case %r" % (doc.get("case"), m.get("case")))
        if not (isinstance(doc.get("case"), str) and ("%s kernel" % m.get("benchmark")) in doc["case"]):
            probs.append("artifact case %r does not name the %r kernel" % (doc.get("case"), m.get("benchmark")))
        n_have = blk.get("wall_per_iteration_steady_%s" % u_tok, {}).get("n") if isinstance(blk, dict) else None
        if not ms:
            probs.append("statistic %r is not '<min|median|max> of <n> steady iterations'" % (stat,))
        else:
            if ms.group(1) != s_tok:
                probs.append("statistic %r is not the pointer's %r" % (stat, s_tok))
            if type(n_have) is not int or n_have != int(ms.group(2)):
                probs.append("statistic count %s != artifact n %r" % (ms.group(2), n_have))
    else:
        mp, ms = _PTR_PAIRED.match(ptr), _STAT_PAIRED.match(stat) if isinstance(stat, str) else None
        if not mp:
            return ["pointer %s is not /B<batch>/<ctrl|cand>_<unit>_per_iter_<stat> of the paired schema" % ptr]
        b_ptr, arm, u_tok, s_tok = int(mp.group(1)), mp.group(2), mp.group(3), mp.group(4)
        blk = doc.get("B%d" % batch)
        arm_commit = doc.get("control_commit" if arm == "ctrl" else "candidate_commit")
        if not _commit_matches(m.get("commit"), arm_commit):
            probs.append("commit %r is not the %s arm's commit %r" % (m.get("commit"), arm, arm_commit))
        other = doc.get("candidate_commit" if arm == "ctrl" else "control_commit")
        if _commit_matches(m.get("commit"), other) and not _commit_matches(m.get("commit"), arm_commit):
            probs.append("commit %r belongs to the other arm" % (m.get("commit"),))
        ident = PAIRED_DECK_IDENTITY.get(doc.get("deck"))
        if ident is None or ident != (m.get("case"), m.get("benchmark")):
            probs.append("artifact deck %r does not measure %s/%s" % (doc.get("deck"), m.get("case"), m.get("benchmark")))
        if arm == "cand" and not (isinstance(blk, dict) and blk.get("crc_bitwise_identical_vs_control") is True):
            probs.append("candidate arm not CRC bitwise identical to the control (not a correct kernel)")
        if doc.get("idle_gpu_ok") is not True:
            probs.append("artifact idle_gpu_ok=%r" % (doc.get("idle_gpu_ok"),))
        if not ms:
            probs.append("statistic %r is not '<min|median|max> of <pairs> paired runs x <iters> forced iterations'" % (stat,))
        else:
            if ms.group(1) != s_tok:
                probs.append("statistic %r is not the pointer's %r" % (stat, s_tok))
            if type(doc.get("pairs")) is not int or doc["pairs"] != int(ms.group(2)):
                probs.append("statistic pairs %s != artifact pairs %r" % (ms.group(2), doc.get("pairs")))
            if type(doc.get("force_iterations")) is not int or doc["force_iterations"] != int(ms.group(3)):
                probs.append("statistic iterations %s != artifact force_iterations %r" % (ms.group(3), doc.get("force_iterations")))
            n_pairs = blk.get("iter_ratio", {}).get("n_pairs") if isinstance(blk, dict) else None
            if n_pairs is not None and n_pairs != int(ms.group(2)):
                probs.append("statistic pairs %s != artifact B%d n_pairs %r" % (ms.group(2), batch, n_pairs))
    if b_ptr != batch:
        probs.append("pointer batch block B%d is not the row's batch B=%d" % (b_ptr, batch))
    if not isinstance(blk, dict) or type(blk.get("batch")) is not int or blk["batch"] != batch:
        probs.append("artifact block B%d records batch %r, not %d" % (batch, blk.get("batch") if isinstance(blk, dict) else None, batch))
    want_u = UNIT_SECONDS[u_tok]
    if not isinstance(unit, float) or abs(unit - want_u) > 1e-12 * want_u:
        probs.append("artifact_value_unit_s %r is not the pointer unit %s (%g s)" % (unit, u_tok, want_u))
    return probs


def verify_measurement(m, root):
    """M7: the cited artifact is a file under the evidence root whose SHA-256 is the cited digest and whose value at the
    cited JSON pointer, times the cited unit, is the measured seconds per iteration. Returns a list of problems."""
    probs = []
    path, digest = m.get("artifact_path"), m.get("artifact_sha256")
    if not isinstance(path, str) or not path or os.path.isabs(path) or ".." in path.split("/"):
        return ["artifact_path %r is not a relative path inside the evidence root" % (path,)]
    if not isinstance(digest, str) or not HEX64.match(digest):
        return ["artifact_sha256 %r is not a SHA-256 hex digest" % (digest,)]
    full = os.path.join(root, path)
    if not os.path.isfile(full):
        return ["artifact %s does not exist" % path]
    data = open(full, "rb").read()
    got = hashlib.sha256(data).hexdigest()
    if got != digest:
        return ["artifact %s has SHA-256 %s, cited %s" % (path, got[:16], digest[:16])]
    try:
        doc = rj.loads(data.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as e:
        return ["artifact %s is not strict JSON: %s" % (path, e)]
    ptr, unit = m.get("artifact_value_pointer"), m.get("artifact_value_unit_s")
    if not isinstance(ptr, str) or not ptr.startswith("/") or not isinstance(unit, float) or not unit > 0:
        return ["artifact value pointer/unit missing"]
    node = doc
    for part in ptr[1:].split("/"):
        part = part.replace("~1", "/").replace("~0", "~")
        if isinstance(node, dict) and part in node:
            node = node[part]
        elif isinstance(node, list) and part.isdigit() and int(part) < len(node):
            node = node[int(part)]
        else:
            return ["artifact %s has no value at %s" % (path, ptr)]
    if not isinstance(node, (int, float)) or isinstance(node, bool) or not math.isfinite(node):
        return ["artifact %s value at %s is not a finite number" % (path, ptr)]
    probs += bind_measurement(m, doc, ptr, unit, path)
    sec = m.get("seconds_per_iteration")
    if not isinstance(sec, float) or abs(node * unit - sec) > 1e-12 * max(abs(sec), 1e-300):
        probs.append("artifact %s value %r x %r != seconds_per_iteration %r" % (path, node, unit, sec))
    return probs


def default_evidence_root():
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def cmd_gates(a):
    const = rj.load(a.constants)
    counts = [rj.load(p) for p in a.counts]
    measured = rj.load(a.measured)["measurements"] if a.measured else []
    root = a.evidence_root or default_evidence_root()
    artifact_problems = []
    for m in measured:
        for p in verify_measurement(m, root):
            artifact_problems.append("%s/%s B=%s: %s" % (m.get("case"), m.get("benchmark"), m.get("batch"), p))
    unsourced, bad_counts = check_counts(counts)
    width_ctx = fit_width_model(const)
    benchmarks, violations = [], []
    for c in counts:
        census_iter = c["census"]["iteration"]
        for name, bench in c["benchmarks"].items():
            eff_opts = bench.get("effective_options", c["options"])
            for B in BATCHES:
                h_strict = bound_horizon(bench, B, const, "strict")
                h_prod = bound_horizon(bench, B, const, "prod")
                arch_strict = bound_arch(bench, census_iter, c["shape"], B, const, "strict", width_ctx)
                arch_prod = bound_arch(bench, census_iter, c["shape"], B, const, "prod", width_ctx)
                if h_strict["h_s"] > arch_strict["l_s"] * (1.0 + 1e-9):
                    violations.append("%s/%s B=%d: horizon H %.3e s > arch lower certificate L %.3e s" % (c["case"], name, B, h_strict["h_s"], arch_strict["l_s"]))
                for prof, ab in (("strict", arch_strict), ("prod", arch_prod)):
                    if ab["u_s"] is not None and ab["l_s"] > ab["u_s"] * (1.0 + 1e-9):
                        violations.append("%s/%s B=%d %s: arch L %.3e s > witness U %.3e s" % (c["case"], name, B, prof, ab["l_s"], ab["u_s"]))
                    if ab["scoreable"] is not False or ab["status"] != "unscoreable" or ab["gate_committed_s"] is not None:
                        violations.append("%s/%s B=%d %s: row is scoreable without a verified witness" % (c["case"], name, B, prof))
                row = {
                    "case": c["case"],
                    "benchmark": name,
                    "batch": B,
                    "status": arch_strict["status"],
                    "scoreable": False,
                    "what": bench["what"],
                    "preregistration": {
                        "case": c["case"],
                        "benchmark": name,
                        "effective_options": eff_opts,
                        "options": eff_opts,
                        "schedule_class": "four_sweep_exact_order",
                        "fp_contract": "strict (--fmad=false, IEEE div/sqrt, oracle fold order); prod reported separately",
                        "iteration_boundary": bench.get("iteration_boundary", "four serial sweeps"),
                        "live_entry_exit": "device-resident AC2[B,MCGRD,MDC,MSC] + COMPDA + epoch tables; exit = updated AC2, COMPDA, convergence status",
                        "batch": B,
                        "batch_composition": "%d identical copies of %s (shared DAG, independent state)" % (B, c["case"]),
                        "bytes_counter": "logical compulsory DRAM bytes (physical DRAM sector amplification requires Nsight/CUPTI hardware counter)",
                    },
                    "horizon": h_strict,
                    "arch_bound": arch_strict,
                    "prod_profile": {
                        "horizon_h_s": h_prod["h_s"],
                        "arch_l_s": arch_prod["l_s"],
                        "arch_u_s": arch_prod["u_s"],
                        "status": arch_prod["status"],
                        "scoreable": arch_prod["scoreable"],
                        "gap_terms": arch_prod["gap_terms"],
                        "note": "fast-FP variant (FMA contraction, prepared reciprocal, re-associated folds): separate build ID & F1 qualification required (ADR-0004 §3)",
                    },
                    "measured": [],
                }
                for m in match_measured(measured, c["case"], name, B, eff_opts):
                    probs = verify_measurement(m, root)
                    ok_h = h_strict["h_s"] <= m["seconds_per_iteration"]
                    ok_l = arch_strict["l_s"] <= m["seconds_per_iteration"]
                    ok_bs = arch_strict["subclasses"]["bulk_sync"]["l_s"] <= m["seconds_per_iteration"]
                    row["measured"].append({
                        "seconds_per_iteration": m["seconds_per_iteration"],
                        "statistic": m.get("statistic"),
                        "commit": m.get("commit"),
                        "artifact_path": m.get("artifact_path"),
                        "artifact_sha256": m.get("artifact_sha256"),
                        "artifact_verified": not probs,
                        "what": m["what"],
                        "evidence": m["evidence"],
                        "over_horizon_H": m["seconds_per_iteration"] / h_strict["h_s"],
                        "over_arch_L": m["seconds_per_iteration"] / arch_strict["l_s"],
                        "over_bulk_sync_L": m["seconds_per_iteration"] / arch_strict["subclasses"]["bulk_sync"]["l_s"],
                        "lower_bound_H_holds": ok_h,
                        "lower_bound_L_holds": ok_l,
                        "lower_bound_bulk_sync_L_holds": ok_bs,
                    })
                    if not (ok_h and ok_l):
                        violations.append("%s/%s B=%d: bound (H=%.3e, L=%.3e) > measured %.3e s" % (
                            c["case"], name, B, h_strict["h_s"], arch_strict["l_s"], m["seconds_per_iteration"]))
                benchmarks.append(row)

    d = const["derived"]
    out = {
        "schema": SCHEMA,
        "card": const["card"],
        "device": const["device"]["name"],
        "rule": "ADR-0004 §1: horizon H is strictly diagnostic (zero carry); every row is unscoreable "
                "(analytical_witness_unverified_no_trace): no verifier of a timed, traced same-class witness with physical DRAM bytes "
                "exists and no code path accepts one. Scoring needs that verifier, <= 1.5*L and <= 1.25*Q, width validation on "
                "all 5 train + 4 held-out widths, independent critic review and a ledger DECISION.",
        "constants_used": {
            "bw_star_bytes_per_s": d["bw_star_bytes_per_s"], "bw_star_kind": d["bw_star_kind"],
            "bw_read_bytes_per_s": d["bw_read_bytes_per_s"], "bw_write_bytes_per_s": d["bw_write_bytes_per_s"],
            "bw_rw_coalesced_bytes_per_s": d["bw_rw_coalesced_bytes_per_s"],
            "bw_capacity_L_bytes_per_s": dram_capacity_lower_bound_bw(d),
            "bw_capacity_L_note": "fastest sampled DRAM stream (empirical rate, not a proven hardware ceiling)",
            "bw_star_over_nominal": d["bw_star_over_nominal"], "class_model_factor": d["class_model_factor"],
            "t_sync_on_device_s": d["t_sync_on_device_s"], "t_grid_barrier_s": d["t_grid_barrier_s"],
            "t_grid_barrier_lanes_s": d["t_grid_barrier_lanes_s"], "t_relay_task_fence_s": d["t_relay_task_fence_s"],
            "s1_floor_s": d["s1_floor_s"],
            "occupancy_source": const["device"].get("occupancy", {}).get("source"),
        },
        "width_validation": width_ctx[2],
        "lower_bound_violations": violations,
        "unsourced_counts": unsourced,
        "invalid_counts": bad_counts,
        "artifact_problems": artifact_problems,
        "benchmarks": benchmarks,
    }
    rj.dump(out, a.out.replace("<card>", const["card"]))
    for r in benchmarks:
        h = r["horizon"]
        ab = r["arch_bound"]
        bs = ab["subclasses"]["bulk_sync"]
        adr = ab["adr_four_sweep_comparator"]
        u_str = ("%6.3f ms" % (1e3 * ab["u_s"])) if ab["u_s"] is not None else "infeasible"
        ms = "; meas " + ", ".join("%.2f ms (%.1fx L)" % (1e3 * m["seconds_per_iteration"], m["over_arch_L"]) for m in r["measured"]) if r["measured"] else ""
        print("%-14s %-14s B=%d  H %6.3f ms | L %6.3f (bs %6.3f) <= U %s | ADR1.5x %6.3f ms | %-11s%s"
              % (r["case"], r["benchmark"], r["batch"], 1e3 * h["h_s"], 1e3 * ab["l_s"], 1e3 * bs["l_s"], u_str,
                 1e3 * adr["t_1p5x_sweep_only_s"], r["status"], ms))
    if violations or unsourced or bad_counts or artifact_problems:
        print("topt: FAIL — " + "; ".join(violations + ["unsourced: " + u for u in unsourced] + bad_counts + artifact_problems)[:4000])
        return 1
    return 0


# ---------------------------------------------------------------------------------------------- synthetic test fixtures
def make_normalized_const(sms, bw_r=1.0, bw_w=1.0, bw_rw=1.0, bw_copy=1.0, op_add_s=1.0, lat_add_s=1.0,
                          t_bar=0.0, t_relay=0.0, max_blocks_per_sm=1):
    """Minimal normalized synthetic constants for exact scheduling / lower-bound tests (occupancy record included)."""
    bw_max = max(bw_r, bw_w, bw_rw, bw_copy)
    return {
        "card": "synthetic_norm",
        "device": {
            "name": "Synthetic", "sms": sms, "warp": 32, "max_threads_per_block": 128, "max_threads_per_sm": 128 * max_blocks_per_sm,
            "regs_per_block": 65536, "regs_per_sm": 65536, "shared_mem_per_block": 65536, "shared_mem_per_block_optin": 65536,
            "shared_mem_per_sm": 65536,
            "occupancy": {"max_blocks_per_sm": max_blocks_per_sm, "reg_alloc_unit": 256, "reg_alloc_granularity": "warp", "max_regs_per_thread": 255,
                          "sub_partitions_per_sm": 4, "smem_alloc_unit": 256, "smem_per_sm_for_occupancy": 65536,
                          "smem_per_block_default_limit": 65536, "smem_per_block_optin_limit": 65536, "reserved_smem_per_block": 0},
        },
        "derived": {
            "bw_star_bytes_per_s": bw_max, "bw_star_kind": "synthetic", "bw_nominal_bytes_per_s": bw_max,
            "bw_read_bytes_per_s": bw_r, "bw_write_bytes_per_s": bw_w, "bw_rw_coalesced_bytes_per_s": bw_rw,
            "bw_update_coalesced_bytes_per_s": bw_rw,
            "bw_by_kind_bytes_per_s": {"mem.read_coalesced": bw_r, "mem.write_coalesced": bw_w, "mem.copy_coalesced64": bw_copy,
                                       "mem.update_coalesced": bw_rw},
            "class_seconds_per_op": {"add": op_add_s, "mul": op_add_s, "div": op_add_s},
            "class_model_factor": 1.0,
            "mix": {"strict_s_per_bin": 1.0, "fma_gain": 1.0, "strict_over_sum_of_classes": 1.0},
            "latency_seconds": {"add": lat_add_s},
            "t_sync_on_device_s": t_relay, "t_grid_barrier_s": t_bar, "t_grid_barrier_lanes_s": t_bar, "t_relay_task_fence_s": t_relay,
            "transfer_bytes_per_s": {"xfer.d2h.pinned.64m": 1e12},
            "transfer_small_call_s": {"xfer.d2h.pinned.4k": 0.0},
        },
    }


def synth_case(level_rows, F, mode, ops=(), byts=(), hoist=(), path_task=None, levels=None, threads=128, regs=16, smem=0):
    """Synthetic (bench, census, shape) from 10-field level rows; census totals are the row sums."""
    rows = [list(r) for r in level_rows]
    S = {k: sum(r[i] * r[9] for r in rows) for i, k in enumerate(LEVEL_ROW_FIELDS[:7])}
    dirs = [r[7] for r in rows if r[1] > 0] + [r[8] for r in rows if r[1] > 0]
    ci = {"tasks": S["w_tot"], "computing": S["w_comp"], "dry": S["w_dry"], "sordup": S["w_sordup"], "bsbt": S["w_bsbt"],
          "sector_bins": S["bins_sordup"] + S["bins_bsbt"], "sector_bins_sordup": S["bins_sordup"], "sector_bins_bsbt": S["bins_bsbt"],
          "sector_dirs_min": min(dirs), "sector_dirs_max": max(dirs), "levels": sum(r[9] for r in rows),
          "active_points": S["w_tot"], "wet_points": S["w_tot"] - S["w_dry"],
          "level_width_histogram": [], "level_comp_width_histogram": rows}
    wh = {}
    for r in rows:
        wh[r[0]] = wh.get(r[0], 0) + r[9]
    ci["level_width_histogram"] = [[w, n] for w, n in sorted(wh.items())]
    nlev = levels if levels is not None else ci["levels"]
    bench = {
        "status": "candidate", "task_class_mode": mode, "computing_tasks": S["w_comp"],
        "sordup_tasks": S["w_sordup"] if mode == "mixed_sordup_bsbt" else 0, "bsbt_tasks": S["w_bsbt"] if mode == "mixed_sordup_bsbt" else 0,
        "dry_tasks": S["w_dry"], "bytes": list(byts), "ops": list(ops), "ops_branch_witness": [], "ops_convergence": [], "hoistable": list(hoist),
        "d2h_convergence_bytes_reference": 0, "d2h_convergence_bytes_device_reduced": 0,
        "cta_footprint": {"threads_per_cta": threads, "smem_min_bytes": smem, "smem_witness_bytes": smem, "regs_per_thread_witness": regs,
                          "upwind_read_bytes": {}, "task_desc_compact_bytes": 0, "source": "synthetic.py:1"},
        "path": {"chain_tasks": nlev, "chain_tasks_sum_of_sweeps": nlev, "cross_sweep_hops": 0, "levels": nlev,
                 "per_task": [{"pattern": "add", "count": path_task}] if path_task else [], "source": "synthetic.py:1"},
        "serial_extra_per_task": [],
    }
    return bench, ci, {"mxc": 1, "myc": 1, "mcgrd": 1, "mdc": 1, "msc": F, "bins": F}


def synth_item(key, count, each, tc="common", unit="task", per_unit=1, **kw):
    d = {"key": key, "name": key, "count": count, "each": each, "task_class": tc, "unit": unit, "per_unit": per_unit, "source": "synthetic.py:1"}
    d.update(kw)
    return d


def make_grid_stencil_case(nx, ny, sweeps=4, unit_in_arith=True, unit_in_path=True):
    """Synthetic nx x ny north/west stencil (4 sequential sweeps) with its exact anti-diagonal level rows."""
    hist = {}
    for w_idx in range(nx + ny - 1):
        w = min(w_idx + 1, nx, ny, nx + ny - 1 - w_idx)
        hist[w] = hist.get(w, 0) + sweeps
    rows = [[w, w, 0, w, 0, w, 0, 1, 1, n] for w, n in sorted(hist.items())]
    tasks = sweeps * nx * ny
    ops = [synth_item("unit_task", tasks, {"add": 1})] if unit_in_arith else []
    return synth_case(rows, 1, "homogeneous", ops=ops, path_task=1 if unit_in_path else None)


def width_ctx_linear(sms, workers, bw=1.0):
    """Normalized width context: per-CTA arithmetic speed constant up to S workers, memory bandwidth constant."""
    return (lambda W: bw, lambda W: min(1.0, float(W) / sms), {"validated": True, "uncertainty_rel": 0.0, "max_measured_width_ctas": workers})


# -------------------------------------------------------------------------------------------- pass-2 fail-first regressions
def regressions_r2(m, const, counts, constants_path):
    """Fail-first regressions for Astra's pass-2 findings B1, B1-U, B2, H3, H4, H5, M6, M7 and E23.
    `m` is the module under test (this module, or a previous revision for the fail-first record).
    Returns [(label, ok, got, want)]."""
    out = []

    def rec(label, fn, want):
        try:
            ok, got = fn()
        except SystemExit as e:
            ok, got = False, "SystemExit: %s" % e
        except Exception as e:  # a crash of the module under test is a failed regression
            ok, got = False, "%s: %s" % (type(e).__name__, e)
        out.append((label, bool(ok), got, want))

    width_ctx = m.fit_width_model(const)
    har = next((c for c in counts if c["case"] == "haringvliet01"), None)
    nest = next((c for c in counts if c["case"] == "canairy_nest"), None)

    # ---- B1: no Python entry may score a row without a verifier (Astra's exact witnesses)
    def b1(witness):
        def fn():
            tr = har["benchmarks"]["transport"]
            try:
                r = m.bound_arch(tr, har["census"]["iteration"], har["shape"], 1, const, "strict", width_ctx, verified_witness=witness)
            except TypeError:
                return True, "verified_witness rejected (TypeError: no such parameter)"
            return (r["status"] != "scoreable" and r.get("gate_committed_s") is None and r.get("scoreable", False) is False,
                    [r["status"], r.get("gate_committed_s")])
        return fn
    rec("B1: Astra witness {trace_verified: True, u_s: None, q_witness: 143571280} cannot score Haringvliet transport B=1",
        b1({"trace_verified": True, "u_s": None, "q_witness": 143571280}), "unscoreable / rejected")
    rec("B1: string 'false' as trace proof cannot score", b1({"trace_verified": "false", "u_s": 1e-9, "q_witness": 1.0}), "unscoreable / rejected")
    rec("B1: bound_arch has no witness override parameter",
        lambda: ("verified_witness" not in inspect.signature(m.bound_arch).parameters, list(inspect.signature(m.bound_arch).parameters)),
        "no verified_witness")

    def b1_33():
        c3 = make_normalized_const(sms=2, op_add_s=0.5, lat_add_s=1.0, max_blocks_per_sm=1)
        b3, ci3, sh3 = make_grid_stencil_case(3, 3, sweeps=4)
        try:
            r = m.bound_arch(b3, ci3, sh3, 1, c3, "strict", width_ctx_linear(2, 2),
                             verified_witness={"u_s": 20.0, "q_witness": 0.0, "trace_verified": "false"})
        except TypeError:
            return True, "rejected"
        return r["status"] != "scoreable", r["status"]
    rec("B1: 3x3 two workers with U=20 and 'false' proof stays unscoreable", b1_33, "unscoreable / rejected")

    # ---- B1-U: Astra's 2x2 north/west diamond, root 1, middle [17, 1], sink 1, 2 workers, 1 CTA/SM, 4 sweeps -> makespan 76
    def b1u():
        cd = make_normalized_const(sms=2, op_add_s=0.5, lat_add_s=1.0, max_blocks_per_sm=1)
        # level rows: root and sink (BSBT, cost 1) 8 levels, middle (SORDUP 17 + BSBT 1) 4 levels; a task alone on its SM
        # takes sms * op_add_s * adds = its cost; per sweep 1 + 17 + 1 = 19 -> 76 exactly (no slack, no path term)
        rows = [[1, 1, 0, 0, 1, 0, 1, 1, 1, 8], [2, 2, 0, 1, 1, 1, 1, 1, 1, 4]]
        ops = [synth_item("cost17", 4, {"add": 17}, tc="sordup"), synth_item("cost1", 12, {"add": 1}, tc="bsbt")]
        bd, cid, shd = synth_case(rows, 1, "mixed_sordup_bsbt", ops=ops)
        r = m.bound_arch(bd, cid, shd, 1, cd, "strict", width_ctx_linear(2, 2))
        us = [r["subclasses"][k]["u_s"] for k in ("bulk_sync", "queue_async")] + [r["u_s"]]
        ok = all(u is None or u >= 76.0 - 1e-9 for u in us) and (r["l_s"] <= 76.0 + 1e-9)
        return ok, {"U_bulk": us[0], "U_queue": us[1], "U": us[2], "L": r["l_s"]}
    rec("B1-U: diamond root 1 / middle [17,1] / sink 1, 4 sweeps, 2 workers: certified U >= 76 >= L", b1u, "U >= 76, L <= 76")

    # ---- B2a: 4 SMs, one task per sweep, stored table byte = 1 time unit, recompute = 4 on its SM -> store-all finishes in 4
    def b2a():
        c4 = make_normalized_const(sms=4, op_add_s=1.0, lat_add_s=0.0, max_blocks_per_sm=1)
        rows = [[1, 1, 0, 1, 0, 1, 0, 1, 1, 4]]
        hoist = [{"key": "h", "name": "h", "count": 4, "ops": {"add": 1.0}, "table_bytes": 1, "input_bytes": 0, "task_class": "common",
                  "unit": "task", "per_unit": 1, "source": "synthetic.py:1"}]
        bb, cib, shb = synth_case(rows, 1, "homogeneous", hoist=hoist)
        r = m.bound_arch(bb, cib, shb, 1, c4, "strict", width_ctx_linear(4, 4))
        lb = r["subclasses"]["bulk_sync"]["l_s"]
        return lb <= 4.0 + 1e-9 and r["l_s"] <= 4.0 + 1e-9, {"L_bulk": lb, "L": r["l_s"]}
    rec("B2a: table 1 vs recompute 4, 4 SMs, 1 task/sweep: L_bulk <= 4 (store-all achieves 4)", b2a, "<= 4")

    # ---- B2b: variable sector, level costs [1] then [2, 2] on 2 SMs, 4 sweeps -> achievable 12
    def b2b():
        c2 = make_normalized_const(sms=2, op_add_s=0.5, lat_add_s=0.0, max_blocks_per_sm=1)
        rows = [[1, 1, 0, 1, 0, 1, 0, 1, 1, 4], [2, 2, 0, 2, 0, 4, 0, 2, 2, 4]]
        ops = [synth_item("per_bin", 20, {"add": 1}, unit="bin")]  # 4 x 1 + 4 x (2 + 2) sector bins
        bv, civ, shv = synth_case(rows, 1, "homogeneous", ops=ops)
        r = m.bound_arch(bv, civ, shv, 1, c2, "strict", width_ctx_linear(2, 2))
        lb = r["subclasses"]["bulk_sync"]["l_s"]
        return lb <= 12.0 + 1e-9 and r["l_s"] <= 12.0 + 1e-9, {"L_bulk": lb, "L": r["l_s"]}
    rec("B2b: variable sectors [1] then [2,2], 2 SMs, 4 sweeps: L <= 12", b2b, "<= 12")

    # ---- B2 controls: (1,1,2) on 2 SMs -> exactly 2; 4x(R=1,W=1) at pure rates 1, mixed rate 2 -> 4
    def b2c():
        ch = make_normalized_const(sms=2, op_add_s=0.5, lat_add_s=0.0, max_blocks_per_sm=1)
        rows = [[3, 3, 0, 1, 2, 1, 2, 1, 1, 1]]
        ops = [synth_item("so2", 1, {"add": 2}, tc="sordup"), synth_item("bs1", 2, {"add": 1}, tc="bsbt")]
        bh, cih, shh = synth_case(rows, 1, "mixed_sordup_bsbt", ops=ops)
        lb = m.bound_arch(bh, cih, shh, 1, ch, "strict", width_ctx_linear(2, 2))["subclasses"]["bulk_sync"]["l_s"]
        return abs(lb - 2.0) <= 1e-9, lb
    rec("B2 control: costs (1,1,2) on 2 SMs gives L_bulk = 2", b2c, 2.0)

    def b2d():
        cr = make_normalized_const(sms=2, bw_r=1.0, bw_w=1.0, bw_rw=2.0, bw_copy=2.0, op_add_s=0.0, lat_add_s=0.0, max_blocks_per_sm=2)
        rows = [[4, 4, 0, 4, 0, 4, 0, 1, 1, 1]]
        byts = [synth_item("r", 4, 1, direction="read", role="sweep_compulsory"), synth_item("w", 4, 1, direction="write", role="sweep_compulsory")]
        br, cir, shr = synth_case(rows, 1, "homogeneous", byts=byts)
        r = m.bound_arch(br, cir, shr, 1, cr, "strict", (lambda W: 2.0, lambda W: 1.0, {"validated": True, "uncertainty_rel": 0.0,
                                                                                       "max_measured_width_ctas": 4}))
        return abs(r["subclasses"]["bulk_sync"]["l_s"] - 4.0) <= 1e-9 and r["l_s"] <= r["u_s"] + 1e-9, [r["l_s"], r["u_s"]]
    rec("B2 control: 4x(R=1,W=1), pure rates 1, mixed 2: L_bulk = 4 <= U", b2d, 4.0)

    # ---- H3: vendor occupancy (warp register granularity)
    def h3(threads, regs, smem, want):
        def fn():
            fake = {"cta_footprint": {"threads_per_cta": threads, "smem_min_bytes": smem, "smem_witness_bytes": smem,
                                      "regs_per_thread_witness": regs, "source": "synthetic.py:1"}}
            r = m.residency_of(fake, const["device"])
            return r["r_witness"] == want, r["r_witness"]
        return fn
    # r3: expectations come from the card's own vendor probe table (a missing key is a failed regression), no literals
    vend = const["device"].get("occupancy", {}).get("probes_threads_regs_smem", {})

    def h3v(label, threads, regs, smem):
        key = "%d:%d:%d" % (threads, regs, smem)
        if key not in vend:
            out.append((label + " [vendor key %s]" % key, False, "vendor probe %s missing from the card record" % key, "present"))
            return
        rec(label + " -> vendor %d CTAs/SM" % vend[key], h3(threads, regs, smem, vend[key]), vend[key])
    h3v("H3: 1000 threads, 65 regs, 5376 B (warp register granularity)", 1000, 65, 5376)
    h3v("H3: 32 threads, 16 regs, 0 B (CTA limit)", 32, 16, 0)
    if har is not None:
        fp = har["benchmarks"]["transport"]["cta_footprint"]
        h3v("H3: registered transport footprint", fp["threads_per_cta"], fp["regs_per_thread_witness"], fp["smem_witness_bytes"])

        def h3u():
            k = copy.deepcopy(har)
            k["benchmarks"]["transport"]["cta_footprint"].update({"threads_per_cta": 1000, "regs_per_thread_witness": 65})
            r = m.bound_arch(k["benchmarks"]["transport"], k["census"]["iteration"], k["shape"], 1, const, "strict", width_ctx)
            return r["u_s"] is None and r["status"] == "unscoreable", r["u_s"]
        rec("H3: unlaunchable footprint gives U = None", h3u, None)

    # ---- H5: mandatory work and complete operation vector
    if har is not None:
        def h5a():
            tr = har["benchmarks"]["transport"]
            emax = [i for i in tr["ops"] if "EMAX" in i.get("name", "") or i.get("key") == "sintgrl_emax"]
            tail = [i for i in tr["ops"] if i.get("key") == "sintgrl_tail"]
            ok = not emax and len(tail) == 1 and tail[0]["each"] == {"mul": 1, "add": 1, "div": 1}
            return ok, {"emax_items": [i["each"] for i in emax], "tail": [i["each"] for i in tail]}
        rec("H5: source-off transport (ISURF=0) carries no EMAX products (swancom1.ftn:5813-5827)", h5a, "no EMAX, tail {1,1,1}")
    if nest is not None:
        def h5b():
            k = copy.deepcopy(nest)
            it = next(i for i in k["benchmarks"]["transport_bsbt"]["ops"] if "BSBT right-hand side" in i["name"])
            it["each"]["add"] = it["each"].get("add", 0) - 3
            _u, bad = m.check_counts([k]) if hasattr(m, "check_counts") else m.check_sources_and_coupling([k])
            return len(bad) > 0, bad[:2]
        rec("H5: deleting the 3 spherical BSBT RHS adds in Canairy nest fails the count check", h5b, "> 0 problems")

        def h5c():
            k = copy.deepcopy(nest)
            k["benchmarks"]["transport"]["ops"] = [i for i in k["benchmarks"]["transport"]["ops"] if "STRSD explicit neighbour products" not in i["name"]]
            _u, bad = m.check_counts([k]) if hasattr(m, "check_counts") else m.check_sources_and_coupling([k])
            return len(bad) > 0, bad[:2]
        rec("H5: deleting a required item (STRSD products) fails the count check", h5c, "> 0 problems")

    # ---- H4: exact SOLMAT coupling
    if har is not None:
        def h4(mut):
            def fn():
                k = copy.deepcopy(har)
                g = next(g for g in k["benchmarks"]["transport"]["hoistable"] if g.get("task_class") == "sordup")
                mut(g)
                _u, bad = m.check_counts([k]) if hasattr(m, "check_counts") else m.check_sources_and_coupling([k])
                return len(bad) > 0, bad[:2]
            return fn

        def dbl_ops(g):
            f = g["ops"]["div"]
            for o in ("mul", "add", "div"):
                g["ops"][o] += f

        def dbl_factor(g):
            dbl_ops(g)
            if "factor_ops_per_row" in g:
                g["factor_ops_per_row"] = {o: 2 * v for o, v in g["factor_ops_per_row"].items()}
            if "factor_ops" in g:
                g["factor_ops"] = {o: 2 * v for o, v in g["factor_ops"].items()}
        rec("H4: doubling only the SORDUP factor work in ops fails", h4(dbl_ops), "> 0 problems")
        rec("H4: doubling the SORDUP factor work and its per-row record fails", h4(dbl_factor), "> 0 problems")
        rec("H4: doubling the SORDUP factor rows fails", h4(lambda g: g.__setitem__("factor_rows", 2 * g["factor_rows"])), "> 0 problems")

    # ---- M6: tag-to-CTA identity
    def m6(fam):
        def fn():
            k = copy.deepcopy(const)
            ser = k["derived"]["width_scaling"][fam]
            s1 = next(r for r in ser if r["tag"] == "s1")
            for i, r in enumerate(ser):
                if r["tag"] == "s2":
                    ser[i] = dict(s1, tag="s2")
            _a, _b, rep = m.fit_width_model(k)
            return not rep["validated"], rep[fam].get("identity_problems", rep[fam].get("missing_heldout_tags"))
        return fn
    for fam in ("mem_update", "mix_strict"):
        rec("M6: s1 measurement copied into the s2 row (s2 tag kept) fails %s validation" % fam, m6(fam), "not validated")

    def m6b():
        k = copy.deepcopy(const)
        ser = k["derived"]["width_scaling"]["mem_update"]
        s1 = next(r for r in ser if r["tag"] == "s1")
        for i, r in enumerate(ser):
            if r["tag"] == "s2":
                ser[i] = dict(s1, tag="s2", ctas=r["ctas"], name=r["name"])
        _a, _b, rep = m.fit_width_model(k)
        return not rep["validated"], rep["mem_update"].get("identity_problems")
    rec("M6: s1 value under the s2 name/width (no independent 2S sample) fails validation", m6b, "not validated")

    # ---- M7: comparator artifact digest verified at the evidence gate
    def m7(mut):
        def fn():
            with tempfile.TemporaryDirectory() as td:
                mpath = os.path.join(td, "measured.json")
                meas = rj.load(os.path.join(default_evidence_root(), "tests", "perf", "measured_%s.json" % const["card"]))
                mut(meas)
                rj.dump(meas, mpath)
                counts_paths = [os.path.join(default_evidence_root(), "tests", "perf", "counts_haringvliet01.json")]
                p = subprocess.run([sys.executable, "-I", m.__file__, "gates", "--constants", constants_path, "--counts"] + counts_paths +
                                   ["--measured", mpath, "--out", os.path.join(td, "g.json")], capture_output=True, text=True)
                return p.returncode != 0, p.returncode
        return fn

    def zero_hash(meas):
        for x in meas["measurements"]:
            if x["benchmark"] == "transport":
                x["artifact_sha256"] = "0" * 64

    def bad_value(meas):
        for x in meas["measurements"]:
            if x["benchmark"] == "transport" and x["batch"] == 1:
                x["seconds_per_iteration"] = x["seconds_per_iteration"] * 0.5
                break
    def m7_control():
        ok, rc = m7(lambda meas: None)()
        return (not ok), rc
    rec("M7 control: the committed measured file passes the gates CLI (artifacts verified)", m7_control, "exit 0")
    rec("M7: substituted all-zero artifact hash fails the gates CLI", m7(zero_hash), "exit != 0")
    rec("M7: a measured value that is not the artifact's value fails the gates CLI", m7(bad_value), "exit != 0")

    # ---- E23: strict JSON decoding of evidence
    for label, ok in rj.selftest():
        out.append(("E23: strict JSON " + label, ok, ok, True))

    def e23_cli():
        with tempfile.TemporaryDirectory() as td:
            txt = open(constants_path).read()
            dup = txt.replace('"bw_star_bytes_per_s": ', '"bw_star_bytes_per_s": 1e309, "bw_star_bytes_per_s": ', 1)
            p1 = os.path.join(td, "c.json")
            open(p1, "w").write(dup)
            counts_paths = [os.path.join(default_evidence_root(), "tests", "perf", "counts_haringvliet01.json")]
            p = subprocess.run([sys.executable, "-I", m.__file__, "gates", "--constants", p1, "--counts"] + counts_paths +
                               ["--out", os.path.join(td, "g.json")], capture_output=True, text=True)
            return p.returncode != 0, p.returncode
    rec("E23: a duplicate key hiding 1e309 in the constants fails the gates CLI", e23_cli, "exit != 0")
    return out


# -------------------------------------------------------------------------------------------- pass-3 fail-first regressions
def synthetic_occupancy_fixture():
    return os.path.join(default_evidence_root(), "tests", "perf", "occupancy_synthetic.json")


def regressions_r3(m, const, counts, constants_path):
    """Fail-first regressions for Astra's pass-3 findings: M7 binding (batch, arm, commit, statistic, unit) and H3
    (default static shared-memory limit, vendor parity on synthetic records of other capabilities). `m` is the module
    under test. Returns [(label, ok, got, want)]."""
    out = []

    def rec(label, fn, want):
        try:
            ok, got = fn()
        except SystemExit as e:
            ok, got = False, "SystemExit: %s" % e
        except Exception as e:
            ok, got = False, "%s: %s" % (type(e).__name__, e)
        out.append((label, bool(ok), got, want))

    root = default_evidence_root()
    meas_path = os.path.join(root, "tests", "perf", "measured_%s.json" % const["card"])
    counts_paths = [os.path.join(root, "tests", "perf", "counts_haringvliet01.json")]

    def run_cli(meas):
        with tempfile.TemporaryDirectory() as td:
            mpath = os.path.join(td, "measured.json")
            rj.dump(meas, mpath)
            p = subprocess.run([sys.executable, "-I", m.__file__, "gates", "--constants", constants_path, "--counts"] + counts_paths +
                               ["--measured", mpath, "--out", os.path.join(td, "g.json")], capture_output=True, text=True)
            verified = []
            if os.path.exists(os.path.join(td, "g.json")):
                g = rj.load(os.path.join(td, "g.json"))
                verified = [((b.get("batch"), x.get("commit"), x.get("seconds_per_iteration")), x.get("artifact_verified"))
                            for b in g.get("benchmarks", []) for x in b.get("measured", [])]
            return p.returncode, verified

    def rows(meas, bench, commit=None, batch=None):
        return [x for x in meas["measurements"] if x["benchmark"] == bench and (commit is None or x["commit"] == commit)
                and (batch is None or x["batch"] == batch)]

    def m7(mut, rows_of):
        """The mutation must be refused by verify_measurement on every touched row AND by the gates CLI (exit 1)."""
        def fn():
            meas = rj.load(meas_path)
            mut(meas)
            touched = rows_of(meas)
            direct = [bool(m.verify_measurement(x, root)) for x in touched]
            rc, verified = run_cli(meas)
            keys = {(x["batch"], x["commit"], x["seconds_per_iteration"]) for x in touched}
            mutated_verified = [v for k, v in verified if k in keys]  # a mutated row may match no gates row (then absent)
            ok = bool(direct) and all(direct) and rc != 0 and True not in mutated_verified
            return ok, {"refused_rows": direct, "cli_rc": rc, "mutated_rows_artifact_verified": mutated_verified}
        return fn

    def m7_control():
        meas = rj.load(meas_path)
        direct = [m.verify_measurement(x, root) for x in meas["measurements"]]
        rc, verified = run_cli(meas)
        return rc == 0 and not any(direct) and len(verified) == len(direct) and all(v for _k, v in verified), \
            {"problems": sum(map(len, direct)), "cli_rc": rc, "verified_rows": len(verified)}
    rec("M7-r3 control: every committed measured row binds and verifies (CLI exit 0)", m7_control, "exit 0")

    cand = lambda meas: [x for x in meas["measurements"] if x["benchmark"] == "transport" and x["artifact_value_pointer"].split("/")[-1].startswith("cand_")]

    def swap_cand_batch(meas):  # Astra's exact probe: swap only the batch labels of the two candidate rows
        a, b = cand(meas)
        a["batch"], b["batch"] = b["batch"], a["batch"]
    rec("M7-r3: swapping only the batch labels of the two candidate transport rows is refused", m7(swap_cand_batch, cand), "refused, exit 1")

    def b1_to_b8_ptr(meas):  # B=1 candidate row reads the B=8 block (value made consistent)
        x = [r for r in cand(meas) if r["batch"] == 1][0]
        y = [r for r in cand(meas) if r["batch"] == 8][0]
        x["artifact_value_pointer"], x["seconds_per_iteration"] = y["artifact_value_pointer"], y["seconds_per_iteration"]
    rec("M7-r3: a B=1 row pointing at /B8/... (value consistent) is refused",
        m7(b1_to_b8_ptr, lambda meas: [r for r in cand(meas) if r["batch"] == 1]), "refused, exit 1")

    def swap_arm(meas):  # ctrl <-> cand pointers on every transport row, values made consistent, commits kept
        for B in (1, 8):
            ctrl = [r for r in rows(meas, "transport", batch=B) if "/ctrl_" in r["artifact_value_pointer"]][0]
            cnd = [r for r in rows(meas, "transport", batch=B) if "/cand_" in r["artifact_value_pointer"]][0]
            ctrl["artifact_value_pointer"], cnd["artifact_value_pointer"] = cnd["artifact_value_pointer"], ctrl["artifact_value_pointer"]
            ctrl["seconds_per_iteration"], cnd["seconds_per_iteration"] = cnd["seconds_per_iteration"], ctrl["seconds_per_iteration"]
    rec("M7-r3: swapping ctrl_/cand_ pointers (wrong arm for the cited commit) is refused",
        m7(swap_arm, lambda meas: rows(meas, "transport")), "refused, exit 1")

    def stat_median_as_min(meas):
        for x in rows(meas, "transport"):
            x["statistic"] = x["statistic"].replace("median of", "min of", 1)
    rec("M7-r3: 'min of ...' statistic on a median pointer is refused", m7(stat_median_as_min, lambda meas: rows(meas, "transport")), "refused, exit 1")

    def stat_min_as_median(meas):
        for x in rows(meas, "probe"):
            x["statistic"] = x["statistic"].replace("min of", "median of", 1)
    rec("M7-r3: 'median of ...' statistic on a min pointer is refused", m7(stat_min_as_median, lambda meas: rows(meas, "probe")), "refused, exit 1")

    def stat_count(meas):
        for x in rows(meas, "transport"):
            x["statistic"] = x["statistic"].replace("of 12 paired", "of 11 paired", 1)
    rec("M7-r3: a statistic sample count that is not the artifact's is refused", m7(stat_count, lambda meas: rows(meas, "transport")), "refused, exit 1")

    def unit_s(meas):  # unit 1.0 with a _ms pointer, value made consistent
        for x in rows(meas, "transport"):
            x["artifact_value_unit_s"] = 1.0
            x["seconds_per_iteration"] = x["seconds_per_iteration"] * 1000.0
    rec("M7-r3: artifact_value_unit_s 1.0 on a _ms pointer (value consistent) is refused", m7(unit_s, lambda meas: rows(meas, "transport")), "refused, exit 1")

    def commit_other(meas):  # the probe artifact's commit on a transport row
        for x in rows(meas, "transport"):
            x["commit"] = "9dcac2b"
    rec("M7-r3: a commit that is neither arm of the paired artifact is refused", m7(commit_other, lambda meas: rows(meas, "transport")), "refused, exit 1")

    def unknown_schema(meas):  # benchmark relabelled: the probe artifact does not measure transport
        for x in rows(meas, "probe"):
            x["benchmark"] = "transport"
    rec("M7-r3: a row whose artifact measures another benchmark is refused",
        m7(unknown_schema, lambda meas: [x for x in meas["measurements"] if "probe" in x["artifact_path"]]), "refused")

    # ---- H3 (r3): default function attributes cap static shared memory at the default limit; vendor parity elsewhere
    fx = rj.load(synthetic_occupancy_fixture()) if os.path.exists(synthetic_occupancy_fixture()) else {"records": []}
    recs = {r["label"]: r["device"] for r in fx.get("records", [])}
    for lbl, dev in sorted(recs.items()):
        def parity(dev=dev):
            p = dev["occupancy"]["probes_threads_regs_smem"]
            mism = [(k, m.occupancy_blocks_per_sm(dev, *(int(v) for v in k.split(":")))[0], w) for k, w in p.items()
                    if m.occupancy_blocks_per_sm(dev, *(int(v) for v in k.split(":")))[0] != w]
            return bool(p) and not mism, {"probes": len(p), "mismatch": mism[:4]}
        rec("H3-r3: occupancy model == vendor calculator on every probe of fixture record %s" % lbl, parity, "0 mismatches")
    syn = recs.get("synthetic_cc86")
    if syn is None:
        out.append(("H3-r3: synthetic cc 8.6 record present in tests/perf/occupancy_synthetic.json", False, sorted(recs), "synthetic_cc86"))
        return out
    vend = syn["occupancy"]["probes_threads_regs_smem"]
    dflt_static = int(syn["shared_mem_per_block"])

    def probe(threads, regs, smem, cond):
        def fn():
            key = "%d:%d:%d" % (threads, regs, smem)
            if key not in vend:
                return False, "vendor probe %s missing" % key
            got = m.occupancy_blocks_per_sm(syn, threads, regs, smem)[0]
            return got == vend[key] and cond(vend[key]), {"model": got, "vendor": vend[key]}
        return fn
    rec("H3-r3: cc 8.6, 128 thr, 64 regs, 65536 B static (between default and opt-in) -> 0 CTAs/SM",
        probe(128, 64, 1 << 16, lambda v: v == 0), 0)
    rec("H3-r3: cc 8.6, 128 thr, 64 regs, default + 1024 B static -> 0 CTAs/SM", probe(128, 64, dflt_static + 1024, lambda v: v == 0), 0)
    rec("H3-r3: cc 8.6, 128 thr, 64 regs, default - reserved B static -> launchable (vendor value)",
        probe(128, 64, dflt_static - int(syn["reserved_shared_mem_per_block"]), lambda v: v >= 1), ">= 1")
    rec("H3-r3: cc 8.6, 32 thr, 16 regs, 0 B -> vendor CTA limit", probe(32, 16, 0, lambda v: v >= 1), "vendor")

    har = next((c for c in counts if c["case"] == "haringvliet01"), None)
    if har is not None:
        width_ctx = m.fit_width_model(const)

        def syn_bound(smem):
            k = copy.deepcopy(const)
            k["device"] = dict(k["device"], **copy.deepcopy(syn))  # synthetic capability fields only inside this helper
            b = copy.deepcopy(har["benchmarks"]["transport"])
            b["cta_footprint"].update({"threads_per_cta": 128, "regs_per_thread_witness": 64, "smem_witness_bytes": smem})
            return m.bound_arch(b, har["census"]["iteration"], har["shape"], 1, k, "strict", width_ctx)

        def h3_u_none():
            r = syn_bound(1 << 16)
            return r["u_s"] is None and r["status"] == "unscoreable" and r["width_and_residency"]["residency"]["occupancy"] == 0, \
                [r["width_and_residency"]["residency"]["occupancy"], r["u_s"]]
        rec("H3-r3: cc 8.6 transport witness with 65536 B static SMEM -> 0 CTAs/SM, U None, unscoreable", h3_u_none, [0, None])

        def h3_u_ctrl():
            r = syn_bound(int(har["benchmarks"]["transport"]["cta_footprint"]["smem_witness_bytes"]))
            return r["u_s"] is not None and r["width_and_residency"]["residency"]["occupancy"] >= 1, \
                [r["width_and_residency"]["residency"]["occupancy"], r["u_s"]]
        rec("H3-r3 control: cc 8.6 transport witness with its registered SMEM is launchable, U finite", h3_u_ctrl, "U finite")
    return out


def cmd_selftest(a):
    """Mutants & fail-first regressions (ADR-0004 invariants, critic pass 1 findings 1-8, pass 2 findings B1..M7, E23)."""
    const = rj.load(a.constants)
    counts = [rj.load(p) for p in a.counts]
    width_ctx = fit_width_model(const)
    results = []

    def check(label, got, want, tol=1e-9):
        ok = abs(got - want) <= tol * max(abs(want), 1e-30)
        results.append({"mutant": label, "got": got, "predicted": want, "ok": ok})

    def assert_true(label, ok, got, want):
        results.append({"mutant": label, "got": got, "predicted": want, "ok": bool(ok)})

    # 0. Structural invariants on committed counts
    unsourced, bad_counts = check_counts(counts)
    assert_true("structural: zero unsourced counts", len(unsourced) == 0, len(unsourced), 0)
    assert_true("structural: census rows, unit identities, complete item vectors, exact SOLMAT coupling", len(bad_counts) == 0, bad_counts[:3], [])

    # 1. Analytic LP checks
    v1, _ = minimax_lambda(1.0, 1.0, [(4.0, 0.0, 2.0)])
    v2, _ = minimax_vertices(1.0, 1.0, [(4.0, 0.0, 2.0)])
    check("LP lambda form analytic", v1, 7.0 / 3.0)
    check("LP vertex form analytic", v2, 7.0 / 3.0)
    lo, up, _x = lp_minimax_box([(1.0, [4.0 * -1.0]), (1.0, [2.0])])  # max(1 + 4(1-x) -> as (5 - 4x), 1 + 2x): shifted below
    lo2, up2, _x2 = lp_minimax_box([(5.0, [-4.0]), (1.0, [2.0])])
    check("per-level LP dual value analytic (max(5-4x, 1+2x) -> 7/3)", lo2, 7.0 / 3.0)
    check("per-level LP primal value analytic", up2, 7.0 / 3.0)
    lo3, up3, _x3 = lp_minimax_box([(3.0, [-1.0, -1.0]), (0.0, [1.0, 0.0]), (0.0, [0.0, 1.0])])
    check("per-level LP two variables (max(3-x-y, x, y) -> 1)", lo3, 1.0)
    del lo, up

    # 2. Pass-1 regressions retained (3x3 and 2S x 2S stencils, width validation, residency, SOLMAT removal, ETOT branch, options)
    c_3x3 = make_normalized_const(sms=2, op_add_s=0.5, lat_add_s=1.0, max_blocks_per_sm=1)
    for mode_lbl, in_a, in_p, need in (("path-only", False, True, 24.0), ("arith-only", True, False, 24.0), ("path+arith", True, True, 48.0)):
        b3, ci3, sh3 = make_grid_stencil_case(3, 3, sweeps=4, unit_in_arith=in_a, unit_in_path=in_p)
        ab3 = bound_arch(b3, ci3, sh3, 1, c_3x3, "strict", width_ctx_linear(2, 2))
        uq3 = ab3["subclasses"]["queue_async"]["u_s"]
        assert_true("reg1a: 3x3 stencil 2 workers 4 sweeps (%s) U_queue >= %g >= L" % (mode_lbl, need),
                    uq3 is not None and uq3 >= need - 1e-9 and ab3["l_s"] <= need + 1e-9, [ab3["l_s"], uq3], ">= %g" % need)
        assert_true("reg1a: 3x3 stencil (%s) unscoreable (no verifier)" % mode_lbl,
                    ab3["status"] == "unscoreable" and NO_VERIFIER_GAP in ab3["gap_terms"] and ab3["scoreable"] is False, ab3["status"], "unscoreable")

    sms_card = int(const["device"]["sms"])
    # 2S x 2S unit-cost stencil with the card's own width fit: a unit task takes one time unit alone on its SM.
    c_56 = make_normalized_const(sms=sms_card, op_add_s=1.0, lat_add_s=1.0, max_blocks_per_sm=1)
    c_56["derived"]["mix"]["strict_s_per_bin"] = const["derived"]["mix"]["strict_s_per_bin"]
    c_56["derived"]["bw_update_coalesced_bytes_per_s"] = const["derived"]["bw_update_coalesced_bytes_per_s"]
    w56 = fit_width_model(dict(c_56, derived=dict(c_56["derived"], width_scaling=const["derived"]["width_scaling"]),
                               best_s_per_unit=const["best_s_per_unit"]))
    c_56["derived"]["class_seconds_per_op"] = {k: w56[1](1) for k in ("add", "mul", "div")}
    need56 = 4 * (5 * sms_card - 1)
    for mode_lbl, in_a, in_p in (("path-only", False, True), ("arith-only", True, False)):
        b56, ci56, sh56 = make_grid_stencil_case(2 * sms_card, 2 * sms_card, sweeps=4, unit_in_arith=in_a, unit_in_path=in_p)
        ab56 = bound_arch(b56, ci56, sh56, 1, c_56, "strict", w56)
        uq56 = ab56["subclasses"]["queue_async"]["u_s"]
        assert_true("reg1b: %dx%d stencil %d workers 4 sweeps (%s) U_queue >= %d" % (2 * sms_card, 2 * sms_card, sms_card, mode_lbl, need56),
                    uq56 is not None and uq56 >= need56 - 1e-9, uq56, ">= %d" % need56)
    # per-CTA speed must not rise with concurrency, else pricing a level at its full concurrency is not an upper bound
    W_hi = int(width_ctx[2]["max_measured_width_ctas"])
    mono = all(width_ctx[0](w + 1) / (w + 1) <= width_ctx[0](w) / w * (1 + 1e-12) and
               width_ctx[1](w + 1) / (w + 1) <= width_ctx[1](w) / w * (1 + 1e-12) for w in range(1, W_hi))
    assert_true("witness premise: per-CTA memory and arithmetic speed non-increasing in concurrency (1..W_max)", mono, mono, True)

    for fam in ("mem_update", "mix_strict"):
        k_drop_s2 = copy.deepcopy(const)
        k_drop_s2["derived"]["width_scaling"][fam] = [r for r in k_drop_s2["derived"]["width_scaling"][fam] if r["tag"] != "s2"]
        _, _, rep_drop = fit_width_model(k_drop_s2)
        assert_true("reg6: dropping s2 from %s fails width validation" % fam,
                    not rep_drop["validated"] and "s2" in rep_drop[fam]["missing_heldout_tags"], rep_drop["validated"], False)
        k_drop_train = copy.deepcopy(const)
        k_drop_train["derived"]["width_scaling"][fam] = [r for r in k_drop_train["derived"]["width_scaling"][fam] if r["tag"] not in ("w4", "q2", "s1", "s4")]
        _, _, rep_tr = fit_width_model(k_drop_train)
        assert_true("reg6: dropping 4 train tags from %s fails without fitting on held-out" % fam,
                    (not rep_tr["validated"]) and rep_tr[fam]["train_tags"] == ["w1"], [rep_tr["validated"], rep_tr[fam]["train_tags"]], [False, ["w1"]])
    assert_true("width validation of the committed constants passes (all identities hold)", width_ctx[2]["validated"],
                [width_ctx[2]["mem_update"]["identity_problems"], width_ctx[2]["mix_strict"]["identity_problems"]], True)

    # occupancy model reproduces every vendor probe of the card's occupancy record
    occ = const["device"].get("occupancy", {})
    probes = occ.get("probes_threads_regs_smem", {})
    mism = []
    for kk, want in probes.items():
        t, r_, s = (int(v) for v in kk.split(":"))
        got = occupancy_blocks_per_sm(const["device"], t, r_, s)[0]
        if got != want:
            mism.append((kk, got, want))
    assert_true("H3: occupancy model == vendor calculator on all %d probes of the card record" % len(probes), probes and not mism, mism[:4], [])

    har_count = next((c for c in counts if c["case"] == "haringvliet01"), None)
    if har_count is not None:
        har_ci = har_count["census"]["iteration"]
        har_tr = har_count["benchmarks"]["transport"]
        k_smem = copy.deepcopy(const)
        for key in ("smem_per_block_default_limit", "smem_per_block_optin_limit"):
            k_smem["device"]["occupancy"][key] = 1024
        ab_smem = bound_arch(har_tr, har_ci, har_count["shape"], 1, k_smem, "strict", width_ctx)
        res_smem = ab_smem["width_and_residency"]["residency"]
        assert_true("reg3: per-block shared memory limit 1024 B -> occupancy 0, U None, unscoreable",
                    res_smem["occupancy"] == 0 and not res_smem["feasible"] and ab_smem["u_s"] is None
                    and "witness_infeasible_residency" in ab_smem["gap_terms"], [res_smem["occupancy"], ab_smem["u_s"]], [0, None])
        k_cta0 = copy.deepcopy(const)
        k_cta0["device"]["occupancy"]["max_blocks_per_sm"] = 0
        ab_cta0 = bound_arch(har_tr, har_ci, har_count["shape"], 1, k_cta0, "strict", width_ctx)
        assert_true("reg3b: max_blocks_per_sm=0 -> occupancy 0, U None",
                    ab_cta0["width_and_residency"]["residency"]["occupancy"] == 0 and ab_cta0["u_s"] is None, ab_cta0["u_s"], None)
        ab_har1 = bound_arch(har_tr, har_ci, har_count["shape"], 1, const, "strict", width_ctx)
        wr_har1 = ab_har1["width_and_residency"]
        assert_true("reg1c: Haringvliet B=1 effective worker cap <= max measured width (no extrapolation past s4)",
                    wr_har1["effective_worker_cap_ctas"] <= wr_har1["max_measured_width_ctas"], wr_har1["effective_worker_cap_ctas"],
                    "<= %d" % wr_har1["max_measured_width_ctas"])

        c_zero_tbl = copy.deepcopy([har_count])
        c_zero_tbl[0]["benchmarks"]["transport"]["hoistable"][0]["table_bytes"] = 0
        c_zero_tbl[0]["benchmarks"]["transport"]["hoistable"][0]["input_bytes"] = 1
        _, bh_tbl = check_counts(c_zero_tbl)
        with tempfile.TemporaryDirectory() as td:
            c_path = td + "/counts_mut.json"
            rj.dump(c_zero_tbl[0], c_path)
            p_cli = subprocess.run([sys.executable, "-I", __file__, "gates", "--constants", a.constants, "--counts", c_path,
                                    "--out", td + "/gates_mut.json"], capture_output=True, text=True)
        assert_true("reg4a: table_bytes=0, input_bytes=1 rejected & CLI exits non-zero", len(bh_tbl) > 0 and p_cli.returncode != 0,
                    [len(bh_tbl), p_cli.returncode], ["> 0", "!= 0"])
        for tc_rm in ("sordup", "bsbt"):
            c_rm = copy.deepcopy([har_count])
            grp = next(g for g in c_rm[0]["benchmarks"]["transport"]["hoistable"] if g.get("task_class") == tc_rm)
            f_rm = grp["ops"].get("div", 0.0)
            grp["ops"]["mul"] -= f_rm
            grp["ops"]["add"] -= f_rm
            grp["ops"].pop("div", None)
            grp["factor_ops_per_row"] = {}
            _, bh_rm = check_counts(c_rm)
            assert_true("reg4: removing SOLMAT factorization from Haringvliet %s group fails" % tc_rm.upper(), len(bh_rm) > 0, len(bh_rm), "> 0")

        har_tr_nob = copy.deepcopy(har_tr)
        har_tr_nob["ops_branch_witness"] = []
        ab_nob = bound_arch(har_tr_nob, har_ci, har_count["shape"], 1, const, "strict", width_ctx)
        assert_true("reg5a: SINTGRL ETOT>0 witness ops raise U while keeping L identical",
                    abs(ab_har1["l_s"] - ab_nob["l_s"]) <= 1e-15 and ab_har1["u_s"] > ab_nob["u_s"],
                    [ab_har1["l_s"] - ab_nob["l_s"], ab_har1["u_s"] - ab_nob["u_s"]], "dL=0, dU>0")

        tr_opts = har_tr["effective_options"]
        bsbt_opts = har_count["benchmarks"]["transport_bsbt"]["effective_options"]
        assert_true("reg7a: source-off transport has IWIND=IWCAP=IQUAD=ITRIAD=ISURF=IBOT=NSTATC=0 and PROPSC=2",
                    all(tr_opts[k] == 0 for k in ("IWIND", "IWCAP", "IQUAD", "ITRIAD", "ISURF", "IBOT", "NSTATC")) and tr_opts["PROPSC"] == 2,
                    tr_opts, "sources=0, NSTATC=0, PROPSC=2")
        assert_true("reg7b: all-BSBT transport_bsbt has PROPSC=1", bsbt_opts["PROPSC"] == 1 and bsbt_opts["NSTATC"] == 0, bsbt_opts["PROPSC"], 1)
        fake_meas = [dict(case="haringvliet01", benchmark="transport", batch=1, effective_options=dict(tr_opts, NSTATC=1)),
                     dict(case="haringvliet01", benchmark="transport", batch=1, effective_options=dict(tr_opts, PROPSC=1)),
                     dict(case="haringvliet01", benchmark="transport", batch=1, effective_options=dict(tr_opts))]
        matched = match_measured(fake_meas, "haringvliet01", "transport", 1, tr_opts)
        assert_true("reg7c: comparator rejects mismatched NSTATC/PROPSC and matches exact effective_options",
                    len(matched) == 1 and matched[0]["effective_options"] == tr_opts, len(matched), 1)

    for c in counts:
        ci = c["census"]["iteration"]
        bsbt_rhs = next((i for i in c["benchmarks"]["transport_bsbt"]["ops"] if i.get("key") == "bsbt_rhs"), None)
        if bsbt_rhs is not None:
            want = {"mul": 4, "add": 3} if c["options"]["KSPHER"] == 0 else {"mul": 6, "add": 3, "div": 2}
            assert_true("%s reg5b: strict BSBT RHS operation vector (swancom5:2151-2169)" % c["case"], bsbt_rhs["each"] == want, bsbt_rhs["each"], want)

        for name, bench in c["benchmarks"].items():
            for B in BATCHES:
                h0 = bound_horizon(bench, B, const, "strict")
                ab0 = bound_arch(bench, ci, c["shape"], B, const, "strict", width_ctx)
                abp = bound_arch(bench, ci, c["shape"], B, const, "prod", width_ctx)
                tag = "%s/%s B=%d" % (c["case"], name, B)
                assert_true(tag + " hierarchy H <= L <= U, unscoreable in strict and prod, per-level LP exact",
                            (h0["h_s"] <= ab0["l_s"] * (1 + 1e-9) and ab0["u_s"] is not None and ab0["l_s"] <= ab0["u_s"] * (1 + 1e-9)
                             and abp["l_s"] <= abp["u_s"] * (1 + 1e-9)
                             and ab0["scoreable"] is False and abp["scoreable"] is False and ab0["status"] == abp["status"] == "unscoreable"
                             and NO_VERIFIER_GAP in ab0["gap_terms"]
                             and ab0["subclasses"]["bulk_sync"]["l_components_s"]["lp_max_rel_gap"] <= 1e-9),
                            [h0["h_s"], ab0["l_s"], ab0["u_s"], ab0["status"], ab0["subclasses"]["bulk_sync"]["l_components_s"]["lp_max_rel_gap"]],
                            "H <= L <= U, unscoreable, LP gap <= 1e-9")
                if not bench["hoistable"]:
                    mm = copy.deepcopy(bench)
                    for i in mm["bytes"]:
                        i["each"] *= 2
                    h1 = bound_horizon(mm, B, const, "strict")
                    check(tag + " bytes x2: H.t_mem", h1["t_mem_s"], 2.0 * h0["t_mem_s"])
                    check(tag + " bytes x2: H", h1["h_s"], max(2.0 * h0["t_mem_s"], h0["t_arith_s"], h0["t_path_s"]))
                    k = copy.deepcopy(const)
                    for key in ("bw_star_bytes_per_s", "bw_read_bytes_per_s", "bw_write_bytes_per_s", "bw_rw_coalesced_bytes_per_s"):
                        k["derived"][key] /= 2.0
                    for bk in k["derived"]["bw_by_kind_bytes_per_s"]:
                        k["derived"]["bw_by_kind_bytes_per_s"][bk] /= 2.0
                    h2 = bound_horizon(bench, B, k, "strict")
                    check(tag + " BW /2: H.t_mem", h2["t_mem_s"], 2.0 * h0["t_mem_s"])
                    check(tag + " BW /2: H", h2["h_s"], max(2.0 * h0["t_mem_s"], h0["t_arith_s"], h0["t_path_s"]))
                    k = copy.deepcopy(const)
                    for op in k["derived"]["class_seconds_per_op"]:
                        k["derived"]["class_seconds_per_op"][op] *= 2.0
                    h3 = bound_horizon(bench, B, k, "strict")
                    check(tag + " op rate /2: H.t_arith", h3["t_arith_s"], 2.0 * h0["t_arith_s"])
                    check(tag + " op rate /2: H", h3["h_s"], max(h0["t_mem_s"], 2.0 * h0["t_arith_s"], h0["t_path_s"]))
                    k = copy.deepcopy(const)
                    for p in k["derived"]["latency_seconds"]:
                        k["derived"]["latency_seconds"][p] *= 2.0
                    h4 = bound_horizon(bench, B, k, "strict")
                    check(tag + " latency x2: H.t_path", h4["t_path_s"], 2.0 * h0["t_path_s"])
                    check(tag + " latency x2: H", h4["h_s"], max(h0["t_mem_s"], h0["t_arith_s"], 2.0 * h0["t_path_s"]))

        bench = c["benchmarks"]["transport"]
        h0 = bound_horizon(bench, 1, const, "strict")
        ab0 = bound_arch(bench, ci, c["shape"], 1, const, "strict", width_ctx)
        tag = "%s/transport B=1" % c["case"]
        mm = copy.deepcopy(bench)
        for i in mm["bytes"]:
            i["each"] *= 2
        for g in mm["hoistable"]:
            g["table_bytes"] *= 2
            g["input_bytes"] *= 2
        k = copy.deepcopy(const)
        for key in ("bw_star_bytes_per_s", "bw_read_bytes_per_s", "bw_write_bytes_per_s", "bw_rw_coalesced_bytes_per_s"):
            k["derived"][key] /= 2.0
        for bk in k["derived"]["bw_by_kind_bytes_per_s"]:
            k["derived"]["bw_by_kind_bytes_per_s"][bk] /= 2.0
        for lbl, r in (("bytes x2", bound_horizon(mm, 1, const, "strict")), ("BW /2", bound_horizon(bench, 1, k, "strict"))):
            thr0, thr = max(h0["t_mem_s"], h0["t_arith_s"]), max(r["t_mem_s"], r["t_arith_s"])
            assert_true("%s %s: throughput rises <= 2x" % (tag, lbl), thr0 < thr <= 2.0 * thr0 * (1 + 1e-12), thr, "(%.6e, %.6e]" % (thr0, 2 * thr0))
        k_div = copy.deepcopy(const)
        k_div["derived"]["class_seconds_per_op"]["div"] *= 2.0
        h_div = bound_horizon(bench, 1, k_div, "strict")
        assert_true(tag + " coupled SOLMAT div x2 raises T_arith", h_div["t_arith_s"] > h0["t_arith_s"], h_div["t_arith_s"], "> %.6e" % h0["t_arith_s"])
        k_bar = copy.deepcopy(const)
        t_bar0 = k_bar["derived"]["t_grid_barrier_s"]
        k_bar["derived"]["t_grid_barrier_s"] = 2.0 * t_bar0
        ab_bar = bound_arch(bench, ci, c["shape"], 1, k_bar, "strict", width_ctx)
        check(tag + " barrier x2 shifts bulk_sync L by (levels + 1) barriers",
              ab_bar["subclasses"]["bulk_sync"]["l_s"] - ab0["subclasses"]["bulk_sync"]["l_s"], (bench["path"]["levels"] + 1) * t_bar0)
        # Width collapse: every task in its own level must raise bulk_sync L
        ci_n = copy.deepcopy(ci)
        F = int(c["shape"]["msc"])
        rows_n = []
        for r in ci["level_comp_width_histogram"]:
            lv = parse_level_row(r, F)
            for _ in range(lv["n_levels"]):
                if lv["w_sordup"]:
                    rows_n.append([1, 1, 0, 1, 0, lv["bins_sordup"] // lv["w_sordup"], 0, lv["dirs_min"], lv["dirs_max"], lv["w_sordup"]])
                if lv["w_bsbt"]:
                    rows_n.append([1, 1, 0, 0, 1, 0, lv["bins_bsbt"] // lv["w_bsbt"], lv["dirs_min"], lv["dirs_max"], lv["w_bsbt"]])
                if lv["w_tot"] - lv["w_comp"]:
                    rows_n.append([1, 0, min(1, lv["w_dry"]), 0, 0, 0, 0, 0, 0, lv["w_tot"] - lv["w_comp"]])
        ci_n["level_comp_width_histogram"] = rows_n
        ci_n["level_width_histogram"] = [[1, sum(r[9] for r in rows_n)]]
        bn = copy.deepcopy(bench)
        bn["path"]["levels"] = sum(r[9] for r in rows_n)
        ab_n = bound_arch(bn, ci_n, c["shape"], 1, const, "strict", width_ctx)
        assert_true(tag + " width collapse to one task per level raises bulk_sync L",
                    ab_n["subclasses"]["bulk_sync"]["l_s"] > ab0["subclasses"]["bulk_sync"]["l_s"], ab_n["subclasses"]["bulk_sync"]["l_s"],
                    "> %.6e" % ab0["subclasses"]["bulk_sync"]["l_s"])

    # 3. Pass-2 fail-first regressions
    for label, ok, got, want in regressions_r2(sys.modules[__name__], const, counts, a.constants):
        assert_true("r2 " + label, ok, got, want)
    for label, ok, got, want in regressions_r3(sys.modules[__name__], const, counts, a.constants):
        assert_true("r3 " + label, ok, got, want)

    bad = [r for r in results if not r["ok"]]
    out = {"schema": "swg-roof-selftest 4", "mutants": len(results), "as_predicted": len(results) - len(bad), "failed": bad, "results": results}
    if a.out:
        rj.dump(out, a.out)
    print("topt selftest: %d/%d mutants moved the bound as predicted" % (len(results) - len(bad), len(results)))
    for r in bad[:12]:
        print("  FAIL:", rj.dumps(r)[:400])
    return 0 if not bad else 1


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("gates", "selftest"):
        s = sub.add_parser(name)
        s.add_argument("--constants", required=True)
        s.add_argument("--counts", required=True, nargs="+")
        s.add_argument("--out", required=(name == "gates"))
        if name == "gates":
            s.add_argument("--measured")
            s.add_argument("--evidence-root", help="directory the measured artifacts' paths are relative to (default: this checkout)")
    a = ap.parse_args()
    sys.exit({"gates": cmd_gates, "selftest": cmd_selftest}[a.cmd](a))


if __name__ == "__main__":
    main()
