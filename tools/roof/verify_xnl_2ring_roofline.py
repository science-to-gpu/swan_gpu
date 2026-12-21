#!/usr/bin/env python3
"""tools/roof/verify_xnl_2ring_roofline.py — Strict zero-GPU roofline verifier for XNL 2-Ring.

Closes docs/measurements/XNL_2RING_ROOFLINE_DRAFT.md §9 Q9 (ADR-0004 / ADR-0008):
  - Compiles (or invokes --bin) standalone CPU-only tools/roof/xnl_2ring_census.cpp with zero CUDA deps.
  - Decodes all JSON inputs via tests/lib/swg_evidence.py loads_strict (E23: rejects NaN/Infinity/1e309
    and duplicate keys at any depth).
  - Computes every §§3–6 roofline quantity strictly from live census output + xnl_crown.json +
    constants_nvidia_geforce_gtx_1080_ti.json (device.sms & derived.* only) — zero hard-coded census
    values ever feed any calculation — and asserts every published table anchor across §3 (plan/work
    counts & source-call xf breakdowns), §4 (Q_comp/Q_exec/Q_full & xq), §5.2 (FP32/SMEM/AI/t_dram),
    §6.2 (6+1 primary rows + T/L, T/L_lsu, U/L, U/L_lsu ratios), §6.3 (4 static worst-case rows +
    FP32/SMEM), §6.4 (12x2 width-scaling rows), multi-key IQUAD=53 (K=57), and §6.5 hosted 100x100
    receipts from xnl_crown.json.
  - Supports --selftest with positive verification + fail-closed mutation probes covering every census
    field, op-class breakdown, ordering bound, non-finite JSON, duplicate keys, missing/extra modes,
    and bool-as-int traps.

Usage:
  python3 -I -B -W error tools/roof/verify_xnl_2ring_roofline.py [--bin PATH] [--receipt PATH] [--selftest]
"""
import argparse
import copy
import importlib.util
import math
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile


def _load_evidence_lib(repo_root):
    ev_path = repo_root / "tests" / "lib" / "swg_evidence.py"
    if not ev_path.is_file():
        raise RuntimeError(f"missing evidence library: {ev_path}")
    spec = importlib.util.spec_from_file_location("swg_evidence", str(ev_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to load module spec: {ev_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class RooflineVerifyError(ValueError):
    """Fail-closed verification rejection."""


# ==================================================================================================
# Published table assertion targets (docs/measurements/XNL_2RING_ROOFLINE_DRAFT.md §§3–6, §8).
# Assertion-only targets checked inside `if check_anchors:`; NEVER used as inputs to any calculation!
# ==================================================================================================
EXPECTED_S3_CENSUS = {
    "IQ51": dict(
        slab=1079648, live=1026176,
        n_records_total=21767, n_records_live=20653, n_records_dead=1114,
        rings_total=145, rings_dead_tail=6, rings_krat_skipped=0, r_d=28, r_o=111,
        classes_total=1954, classes_diag=392, classes_off=1475, classes_live=1867,
        sp=67212, sl=1437264, dp=56061.0, dl=1208682.8125,
        active_warps=1817.9375, wt=2118, ws=42131.75, ws_static=48850,
        sync_p0=3, sync_p1=337, sync_p2=2, sync_dscale=0, sync=342,
        kernel_launches=1, xq=0,
        xf_p0=dict(mul=138, add=14, div=98, sqrt=1, exp=0, pow=0, sinh=4, total=255),
        xf_dscale=dict(mul=0, add=0, div=0, sqrt=0, exp=0, pow=0, sinh=0, total=0),
        xf_tuple=(138, 14, 103, 255),
    ),
    "IQ52": dict(
        slab=1079648, live=1026176,
        n_records_total=21767, n_records_live=20653, n_records_dead=1114,
        rings_total=145, rings_dead_tail=6, rings_krat_skipped=0, r_d=28, r_o=111,
        classes_total=1954, classes_diag=392, classes_off=1475, classes_live=1867,
        sp=67212, sl=1437264, dp=56061.0, dl=1208682.8125,
        active_warps=1817.9375, wt=2118, ws=42131.75, ws_static=48850,
        sync_p0=3, sync_p1=337, sync_p2=2, sync_dscale=2, sync=344,
        kernel_launches=2, xq=13408,
        xf_p0=dict(mul=138, add=14, div=98, sqrt=1, exp=0, pow=0, sinh=4, total=255),
        xf_dscale=dict(mul=4824, add=2523, div=125, sqrt=57, exp=1, pow=0, sinh=0, total=7530),
        xf_tuple=(4962, 2537, 286, 7785),
    ),
    "IQ53": dict(
        slab=1401328, live=1347856,
        n_records_total=28290, n_records_live=27176, n_records_dead=1114,
        rings_total=177, rings_dead_tail=6, rings_krat_skipped=0, r_d=28, r_o=143,
        classes_total=2466, classes_diag=392, classes_off=1987, classes_live=2379,
        sp=85644, sl=1880172, dp=66183.0, dl=1416647.6875,
        active_warps=2243.9375, wt=2705, ws=51512.875, ws_static=63580,
        sync_p0=4, sync_p1=401, sync_p2=2, sync_dscale=0, sync=407,
        kernel_launches=1, xq=0,
        xf_p0=dict(mul=766, add=578, div=269, sqrt=52, exp=0, pow=31, sinh=29, total=1725),
        xf_dscale=dict(mul=0, add=0, div=0, sqrt=0, exp=0, pow=0, sinh=0, total=0),
        xf_tuple=(766, 578, 381, 1725),
    ),
}

# §4 per-point state & total traffic breakdown (N = 10,000, B = 1): (Q_exec, Q_comp, Q_full).
EXPECTED_S4_STATE = dict(q_comp_state_bytes=8932, q_exec_state_bytes=8948)
EXPECTED_S4_Q = {
    "IQ51": (9050.6, 9034.6, 9056.0),
    "IQ52": (22458.6, 22442.6, 22464.0),
    "IQ53": (9082.8, 9066.8, 9088.1),
}

# §5.2 derived regime table: (FP32_M, SMEM_MB, AI_int, t_dram_sm61_us, t_dram_sm120_us).
EXPECTED_S5_REGIME = {
    "IQ51": (28.59, 40.12, 3159, 0.0257, 0.0051),
    "IQ52": (28.60, 40.12, 1273, 0.0638, 0.0125),
    "IQ53": (33.51, 47.16, 3690, 0.0258, 0.0051),
    "IQ53_K57": (33.51, 47.16, 2015, 0.0473, 0.0093),
}

# §6.2 primary standalone rows: (Q_exec, H, L, L_lsu, T, U) and ratio columns (T/L, T/L_lsu, U/L, U/L_lsu).
EXPECTED_PRIMARY = {
    ("sm_61", "IQ51"): (9050.6, 6.188, 6.919, 9.394, 36.410, 44.488),
    ("sm_61", "IQ52"): (22458.6, 6.188, 6.919, 9.394, 36.862, 44.617),
    ("sm_61", "IQ53"): (9082.8, 7.274, 8.484, 11.496, 44.706, 54.473),
    ("sm_120", "IQ51"): (9050.6, 0.766, 0.857, 1.164, 3.537, 4.639),
    ("sm_120", "IQ52"): (22458.6, 0.766, 0.857, 1.164, 3.682, 4.661),
    ("sm_120", "IQ53"): (9082.8, 0.900, 1.051, 1.424, 4.456, 5.681),
}

EXPECTED_PRIMARY_RATIOS = {
    ("sm_61", "IQ51"): (5.26, 3.88, 6.43, 4.74),
    ("sm_61", "IQ52"): (5.33, 3.92, 6.45, 4.75),
    ("sm_61", "IQ53"): (5.27, 3.89, 6.42, 4.74),
    ("sm_120", "IQ51"): (4.13, 3.04, 5.41, 3.99),
    ("sm_120", "IQ52"): (4.30, 3.16, 5.44, 4.01),
    ("sm_120", "IQ53"): (4.24, 3.13, 5.41, 3.99),
    ("sm_120", "IQ51_e2"): (4.40, 3.24, 5.41, 3.99),
}

# §6.3 exact SIMT-mirrored 100%-active static worst-case rows: (FP32_M, SMEM_MB, H, L, L_lsu, U).
EXPECTED_STATIC = {
    ("sm_61", "IQ51"): (34.00, 47.43, 7.316, 7.976, 10.857, 51.421),
    ("sm_61", "IQ53"): (44.45, 61.99, 9.562, 10.372, 14.123, 66.875),
    ("sm_120", "IQ51"): (34.00, 47.43, 0.906, 0.988, 1.345, 5.358),
    ("sm_120", "IQ53"): (44.45, 61.99, 1.184, 1.285, 1.749, 6.967),
}

# §6.4 active width & batch scaling table (IQUAD=51, dynamic 16-spectrum mean).
EXPECTED_WIDTH = [
    # (N_pts, B, Q, sm61_esm, sm61_eu, sm61_L, sm61_Llsu, sm61_U, sm120_esm, sm120_eu, sm120_L, sm120_Llsu, sm120_U)
    (15, 1, 77359.7, 1.867, 2.976, 12.884, 17.494, 132.432, 11.333, 18.068, 9.683, 13.148, 84.249),
    (15, 8, 17499.5, 1.167, 1.167, 8.052, 10.934, 51.721, 1.417, 2.258, 1.210, 1.643, 10.456),
    (441, 1, 11274.9, 1.016, 1.029, 7.012, 9.521, 45.578, 1.156, 1.156, 0.988, 1.342, 5.350),
    (441, 8, 9238.9, 1.000, 1.000, 6.902, 9.372, 44.309, 1.012, 1.012, 0.865, 1.174, 4.680),
    (1000, 1, 9974.2, 1.008, 1.025, 6.957, 9.447, 45.402, 1.020, 1.020, 0.871, 1.183, 4.718),
    (1000, 8, 9076.3, 1.001, 1.001, 6.909, 9.381, 44.352, 1.020, 1.020, 0.871, 1.183, 4.717),
    (4999, 1, 9153.3, 1.003, 1.003, 6.920, 9.396, 44.424, 1.020, 1.020, 0.872, 1.184, 4.718),
    (4999, 8, 8973.7, 1.001, 1.001, 6.906, 9.376, 44.348, 1.003, 1.004, 0.857, 1.164, 4.644),
    (10000, 1, 9050.6, 1.002, 1.004, 6.919, 9.394, 44.488, 1.003, 1.003, 0.857, 1.164, 4.639),
    (10000, 8, 8960.8, 1.000, 1.000, 6.904, 9.375, 44.324, 1.001, 1.001, 0.855, 1.161, 4.629),
    (100000, 1, 8958.3, 1.000, 1.000, 6.903, 9.373, 44.317, 1.001, 1.002, 0.855, 1.162, 4.635),
    (100000, 8, 8949.3, 1.000, 1.000, 6.902, 9.372, 44.309, 1.000, 1.000, 0.854, 1.160, 4.625),
]

# Pinned [M] receipt anchors for sm_61 E2 modes (e2_final.json:11-12) when $SWG_DATA is absent.
PINNED_SM61_E2 = {
    "IQ52": 36.8623,
    "IQ53": 44.7055,
}

REQUIRED_MODES = ("IQ51", "IQ52", "IQ53")


def _req_dict(ev, obj, ctx):
    return ev.require_dict(obj, required_keys=(), exact=False, what=ctx)


def _req_int(ev, obj, key, ctx, lo=None):
    if key not in obj:
        raise RooflineVerifyError(f"{ctx}: missing required int key {key!r}")
    val = obj[key]
    if not ev.is_exact_int(val):
        raise RooflineVerifyError(f"{ctx}.{key}: expected exact int, got {type(val).__name__} ({val!r})")
    if lo is not None and val < lo:
        raise RooflineVerifyError(f"{ctx}.{key}: value {val} < minimum {lo}")
    return val


def _req_num(ev, obj, key, ctx, lo=None):
    if key not in obj:
        raise RooflineVerifyError(f"{ctx}: missing required numeric key {key!r}")
    val = obj[key]
    if not ev.is_exact_num(val):
        raise RooflineVerifyError(f"{ctx}.{key}: expected finite number, got {type(val).__name__} ({val!r})")
    fval = float(val)
    if lo is not None and fval < lo:
        raise RooflineVerifyError(f"{ctx}.{key}: value {fval} < minimum {lo}")
    return fval


def _find_cxx(cxx_override):
    if cxx_override:
        return cxx_override
    env_cxx = os.environ.get("CXX")
    if env_cxx and shutil.which(env_cxx):
        return env_cxx
    swg_env = os.environ.get("SWG_ENV", str(pathlib.Path.home() / "src" / "swan_gpu_env"))
    conda_gxx = pathlib.Path(swg_env) / "conda" / "bin" / "g++"
    if conda_gxx.is_file() and os.access(conda_gxx, os.X_OK):
        return str(conda_gxx)
    sys_gxx = shutil.which("g++")
    if sys_gxx:
        return sys_gxx
    raise RuntimeError("no g++ C++17 compiler found (source scripts/host.sh or set --cxx / CXX)")


def _compile_census_bin(repo_root, build_dir, cxx_override):
    src = repo_root / "tools" / "roof" / "xnl_2ring_census.cpp"
    if not src.is_file():
        raise RuntimeError(f"missing census source: {src}")
    out_bin = pathlib.Path(build_dir) / "xnl_2ring_census"
    cxx = _find_cxx(cxx_override)
    cmd = [
        cxx,
        "-O2",
        "-std=c++17",
        "-Wall",
        "-Wextra",
        "-Werror",
        f"-I{repo_root / 'src'}",
        str(src),
        "-o",
        str(out_bin),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"failed to compile xnl_2ring_census (rc={proc.returncode}):\n{proc.stderr}")
    return out_bin


def _run_census_bin(bin_path, selftest=False):
    cmd = [str(bin_path)]
    if selftest:
        cmd.append("--selftest")
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"xnl_2ring_census failed (rc={proc.returncode}): {proc.stderr.strip()}")
    return proc.stdout


def _validate_opcounts(ev, obj, ctx):
    d = _req_dict(ev, obj, ctx)
    mul = _req_int(ev, d, "mul", ctx, lo=0)
    add = _req_int(ev, d, "add", ctx, lo=0)
    div = _req_int(ev, d, "div", ctx, lo=0)
    sq = _req_int(ev, d, "sqrt", ctx, lo=0)
    ex = _req_int(ev, d, "exp", ctx, lo=0)
    pw = _req_int(ev, d, "pow", ctx, lo=0)
    sh = _req_int(ev, d, "sinh", ctx, lo=0)
    tot = _req_int(ev, d, "total", ctx, lo=0)
    if tot != mul + add + div + sq + ex + pw + sh:
        raise RooflineVerifyError(f"{ctx}.total={tot} != component sum {mul + add + div + sq + ex + pw + sh}")
    return dict(mul=mul, add=add, div=div, sqrt=sq, exp=ex, pow=pw, sinh=sh, total=tot)


def validate_census_doc(ev, census_raw):
    doc = _req_dict(ev, census_raw, "census")
    if doc.get("schema") != "swg-xnl-2ring-census/1":
        raise RooflineVerifyError(f"census: unexpected schema {doc.get('schema')!r}")

    grid = _req_dict(ev, doc.get("grid"), "census.grid")
    msc = _req_int(ev, grid, "msc", "census.grid", lo=2)
    mdc = _req_int(ev, grid, "mdc", "census.grid", lo=2)
    nbins = _req_int(ev, grid, "nbins", "census.grid", lo=4)
    if nbins != msc * mdc:
        raise RooflineVerifyError(f"census.grid.nbins={nbins} != msc*mdc ({msc * mdc})")
    n_templates = _req_int(ev, grid, "n_templates", "census.grid", lo=1)
    warp_size = _req_int(ev, grid, "warp_size", "census.grid", lo=1)
    sizeof_real = _req_int(ev, grid, "sizeof_real", "census.grid", lo=1)
    sizeof_int32 = _req_int(ev, grid, "sizeof_int32", "census.grid", lo=1)
    sizeof_rec48 = _req_int(ev, grid, "sizeof_rec48", "census.grid", lo=1)

    ppb = _req_dict(ev, doc.get("per_point_bytes"), "census.per_point_bytes")
    ac2_b = _req_int(ev, ppb, "ac2_bytes", "census.per_point_bytes", lo=1)
    mem_b = _req_int(ev, ppb, "memnl4_bytes", "census.per_point_bytes", lo=1)
    dep_b = _req_int(ev, ppb, "depth_bytes", "census.per_point_bytes", lo=1)
    q_comp_state = _req_int(ev, ppb, "q_comp_state_bytes", "census.per_point_bytes", lo=1)
    wl_meta = _req_int(ev, ppb, "worklist_meta_bytes", "census.per_point_bytes", lo=0)
    wl_ev = _req_int(ev, ppb, "work_events_bytes", "census.per_point_bytes", lo=0)
    q_exec_state = _req_int(ev, ppb, "q_exec_state_bytes", "census.per_point_bytes", lo=1)
    if ac2_b != nbins * sizeof_real or mem_b != nbins * sizeof_real or dep_b != sizeof_real:
        raise RooflineVerifyError("census.per_point_bytes: inconsistent state byte formulas")
    if q_comp_state != ac2_b + mem_b + dep_b:
        raise RooflineVerifyError("census.per_point_bytes: q_comp_state_bytes mismatch")
    if q_exec_state != q_comp_state + wl_meta + wl_ev:
        raise RooflineVerifyError("census.per_point_bytes: q_exec_state_bytes mismatch")

    modes_raw = _req_dict(ev, doc.get("modes"), "census.modes")
    got_modes = set(modes_raw.keys())
    req_modes = set(REQUIRED_MODES)
    if got_modes != req_modes:
        missing = sorted(req_modes - got_modes)
        extra = sorted(got_modes - req_modes)
        raise RooflineVerifyError(f"census.modes key mismatch: missing={missing} extra={extra}")

    a16 = lambda b: (b + 15) & ~15
    parsed_modes = {}
    for mk in REQUIRED_MODES:
        ctx = f"census.modes.{mk}"
        m = _req_dict(ev, modes_raw[mk], ctx)
        nkq = _req_int(ev, m, "nkq", ctx, lo=2)
        naq = _req_int(ev, m, "naq", ctx, lo=2)
        m_nbins = _req_int(ev, m, "nbins", ctx, lo=4)
        n_tail = _req_int(ev, m, "n_tail", ctx, lo=1)
        tail_bins = _req_int(ev, m, "tail_bins", ctx, lo=1)
        max_rc = _req_int(ev, m, "max_ring_classes", ctx, lo=2)
        smem_bytes = _req_int(ev, m, "smem_bytes", ctx, lo=1)
        if nkq != msc or naq != mdc or m_nbins != nbins or tail_bins != n_tail * naq:
            raise RooflineVerifyError(f"{ctx}: spectral dimensions inconsistent with grid")
        exp_smem = (
            a16(m_nbins * sizeof_real) * 2
            + a16(naq * (max_rc - 1) * sizeof_real)
            + a16(naq * max_rc * sizeof_real)
            + a16(5 * nkq * sizeof_real)
            + a16(64)
        )
        if smem_bytes != exp_smem:
            raise RooflineVerifyError(f"{ctx}.smem_bytes={smem_bytes} != contract formula {exp_smem}")

        slab = _req_int(ev, m, "slab", ctx, lo=1)
        live = _req_int(ev, m, "live", ctx, lo=1)
        recs_tot = _req_int(ev, m, "n_records_total", ctx, lo=1)
        recs_live = _req_int(ev, m, "n_records_live", ctx, lo=1)
        recs_dead = _req_int(ev, m, "n_records_dead", ctx, lo=0)
        if live > slab or recs_live + recs_dead != recs_tot or (slab - live) != recs_dead * sizeof_rec48:
            raise RooflineVerifyError(f"{ctx}: slab/live/record byte invariant violated")

        rings_tot = _req_int(ev, m, "rings_total", ctx, lo=1)
        rings_dt = _req_int(ev, m, "rings_dead_tail", ctx, lo=0)
        rings_kr = _req_int(ev, m, "rings_krat_skipped", ctx, lo=0)
        r_d = _req_int(ev, m, "r_d", ctx, lo=1)
        r_o = _req_int(ev, m, "r_o", ctx, lo=1)
        if r_d + r_o + rings_dt + rings_kr != rings_tot:
            raise RooflineVerifyError(f"{ctx}: ring count sum mismatch")

        cls_tot = _req_int(ev, m, "classes_total", ctx, lo=1)
        cls_diag = _req_int(ev, m, "classes_diag", ctx, lo=1)
        cls_off = _req_int(ev, m, "classes_off", ctx, lo=1)
        cls_live = _req_int(ev, m, "classes_live", ctx, lo=1)
        if cls_diag + cls_off != cls_live or cls_live > cls_tot:
            raise RooflineVerifyError(f"{ctx}: class count invariant violated")

        sp = _req_int(ev, m, "sp", ctx, lo=1)
        sl = _req_int(ev, m, "sl", ctx, lo=1)
        wt = _req_int(ev, m, "wt", ctx, lo=1)
        ws_static = _req_int(ev, m, "ws_static", ctx, lo=1)
        ws_static_max = _req_int(ev, m, "ws_static_max_nloc", ctx, lo=1)
        if ws_static_max > ws_static:
            raise RooflineVerifyError(f"{ctx}: ws_static_max_nloc > ws_static")

        dp_sum16 = _req_int(ev, m, "dp_sum16", ctx, lo=1)
        dl_sum16 = _req_int(ev, m, "dl_sum16", ctx, lo=1)
        aw_sum16 = _req_int(ev, m, "active_warps_sum16", ctx, lo=1)
        ws_sum16 = _req_int(ev, m, "ws_sum16", ctx, lo=1)
        dp = _req_num(ev, m, "dp", ctx, lo=0.0)
        dl = _req_num(ev, m, "dl", ctx, lo=0.0)
        aw = _req_num(ev, m, "active_warps", ctx, lo=0.0)
        ws = _req_num(ev, m, "ws", ctx, lo=0.0)
        if abs(dp - dp_sum16 / float(n_templates)) > 1e-9:
            raise RooflineVerifyError(f"{ctx}: dp={dp} != dp_sum16/{n_templates}")
        if abs(dl - dl_sum16 / float(n_templates)) > 1e-9:
            raise RooflineVerifyError(f"{ctx}: dl={dl} != dl_sum16/{n_templates}")
        if abs(aw - aw_sum16 / float(n_templates)) > 1e-9:
            raise RooflineVerifyError(f"{ctx}: active_warps={aw} != active_warps_sum16/{n_templates}")
        if abs(ws - ws_sum16 / float(n_templates)) > 1e-9:
            raise RooflineVerifyError(f"{ctx}: ws={ws} != ws_sum16/{n_templates}")
        if dp <= 0.0 or dp > float(sp) or dl <= 0.0 or dl > float(sl) or aw > float(wt):
            raise RooflineVerifyError(f"{ctx}: dynamic counts exceed static bounds")
        if ws <= 0.0 or ws > float(ws_static):
            raise RooflineVerifyError(f"{ctx}: dynamic ws={ws} outside (0, ws_static={ws_static}]")
        if float(warp_size) * ws < dl - 1e-9 or float(warp_size) * float(ws_static) < float(sl) - 1e-9:
            raise RooflineVerifyError(f"{ctx}: warp lane efficiency rho_w < 1.0")

        sync_p0 = _req_int(ev, m, "sync_p0", ctx, lo=0)
        sync_p1 = _req_int(ev, m, "sync_p1", ctx, lo=0)
        sync_p2 = _req_int(ev, m, "sync_p2", ctx, lo=0)
        sync_ds = _req_int(ev, m, "sync_dscale", ctx, lo=0)
        sync = _req_int(ev, m, "sync", ctx, lo=1)
        if sync != sync_p0 + sync_p1 + sync_p2 + sync_ds:
            raise RooflineVerifyError(f"{ctx}: sync={sync} != phase sum {sync_p0 + sync_p1 + sync_p2 + sync_ds}")

        xq = _req_int(ev, m, "xq", ctx, lo=0)
        ds_bins = _req_int(ev, m, "dscale_serial_bins", ctx, lo=0)
        kernel_launches = _req_int(ev, m, "kernel_launches", ctx, lo=1)
        xf_p0 = _validate_opcounts(ev, m.get("xf_p0"), f"{ctx}.xf_p0")
        xf_ds = _validate_opcounts(ev, m.get("xf_dscale"), f"{ctx}.xf_dscale")
        xf_mul = _req_int(ev, m, "xf_mul", ctx, lo=0)
        xf_add = _req_int(ev, m, "xf_add", ctx, lo=0)
        xf_sfu = _req_int(ev, m, "xf_sfu", ctx, lo=0)
        xf = _req_int(ev, m, "xf", ctx, lo=0)
        if xf_mul != xf_p0["mul"] + xf_ds["mul"] or xf_add != xf_p0["add"] + xf_ds["add"]:
            raise RooflineVerifyError(f"{ctx}: xf_mul/xf_add breakdown mismatch")
        if xf != xf_mul + xf_add + xf_sfu or xf != xf_p0["total"] + xf_ds["total"]:
            raise RooflineVerifyError(f"{ctx}: xf total mismatch")

        parsed_modes[mk] = dict(
            nkq=nkq, naq=naq, nbins=m_nbins, n_tail=n_tail, tail_bins=tail_bins,
            max_ring_classes=max_rc, smem_bytes=smem_bytes,
            slab=slab, live=live, n_records_total=recs_tot, n_records_live=recs_live, n_records_dead=recs_dead,
            rings_total=rings_tot, rings_dead_tail=rings_dt, rings_krat_skipped=rings_kr, r_d=r_d, r_o=r_o,
            classes_total=cls_tot, classes_diag=cls_diag, classes_off=cls_off, classes_live=cls_live,
            sp=sp, sl=sl, wt=wt, ws_static=ws_static,
            dp=dp, dl=dl, active_warps=aw, ws=ws,
            sync_p0=sync_p0, sync_p1=sync_p1, sync_p2=sync_p2, sync_dscale=sync_ds, sync=sync,
            xq=xq, dscale_serial_bins=ds_bins, kernel_launches=kernel_launches,
            xf_p0=xf_p0, xf_dscale=xf_ds, xf_mul=xf_mul, xf_add=xf_add, xf_sfu=xf_sfu, xf=xf,
        )

    return dict(
        grid=dict(msc=msc, mdc=mdc, nbins=nbins, n_templates=n_templates, warp_size=warp_size,
                  sizeof_real=sizeof_real, sizeof_int32=sizeof_int32, sizeof_rec48=sizeof_rec48),
        per_point_bytes=dict(q_comp_state_bytes=q_comp_state, q_exec_state_bytes=q_exec_state),
        modes=parsed_modes,
    )


def build_card_models(ev, crown, c61):
    # Read ONLY device.sms and derived.* from constants_nvidia_geforce_gtx_1080_ti.json.
    c61_dev = _req_dict(ev, c61.get("device"), "c61.device")
    c61_der = _req_dict(ev, c61.get("derived"), "c61.derived")
    s61 = _req_int(ev, c61_dev, "sms", "c61.device", lo=1)
    clk61 = 1.809e9
    smem61_th = float(s61) * 128.0 * clk61
    smem61_m = _req_num(ev, c61_der, "bw_shared_bytes_per_s", "c61.derived", lo=1.0)
    smem_eff = smem61_m / smem61_th

    ws_block = _req_dict(ev, c61_der.get("width_scaling"), "c61.derived.width_scaling")
    mix_rows = ws_block.get("mix_strict")
    if type(mix_rows) is not list:
        raise RooflineVerifyError("c61.derived.width_scaling.mix_strict must be a list")
    ws61 = {}
    for row in mix_rows:
        rd = _req_dict(ev, row, "c61.width_scaling.row")
        tag = rd.get("tag")
        if type(tag) is str:
            ws61[tag] = _req_num(ev, rd, "s_per_unit", f"c61.width_scaling.{tag}", lo=1e-18)
    for k in ("s1", "s2", "s4"):
        if k not in ws61:
            raise RooflineVerifyError(f"c61.derived.width_scaling.mix_strict missing tag {k!r}")
    s1_pen = ws61["s1"] / ws61["s4"]
    s2_pen = ws61["s2"] / ws61["s4"]

    add_block = _req_dict(ev, c61_der.get("class_additivity"), "c61.derived.class_additivity")
    mix_entry = _req_dict(ev, add_block.get("mix.transport_bin.strict.thr"), "c61.class_additivity.mix")
    mix_u = _req_num(ev, mix_entry, "ratio", "c61.class_additivity.mix", lo=0.1)

    cls_ops = _req_dict(ev, c61_der.get("class_seconds_per_op"), "c61.derived.class_seconds_per_op")
    t_add_61 = _req_num(ev, cls_ops, "add", "c61.class_seconds_per_op", lo=1e-18)
    t_mul_61 = _req_num(ev, cls_ops, "mul", "c61.class_seconds_per_op", lo=1e-18)
    bw_l_61 = _req_num(ev, c61_der, "bw_star_bytes_per_s", "c61.derived", lo=1.0)

    cards_crown = _req_dict(ev, crown.get("cards"), "crown.cards")
    cr61 = _req_dict(ev, cards_crown.get("sm_61"), "crown.cards.sm_61")
    cr120 = _req_dict(ev, cards_crown.get("sm_120"), "crown.cards.sm_120")
    res61 = _req_dict(ev, cr61.get("resources"), "crown.cards.sm_61.resources")
    res120 = _req_dict(ev, cr120.get("resources"), "crown.cards.sm_120.resources")
    c61_ctas = _req_int(ev, res61, "active_ctas_per_sm", "crown.sm_61.resources", lo=1)
    c120_ctas = _req_int(ev, res120, "active_ctas_per_sm", "crown.sm_120.resources", lo=1)
    s120 = _req_int(ev, cr120, "sms", "crown.cards.sm_120", lo=1)
    clk120 = 2.407e9
    smem120_th = float(s120) * 128.0 * clk120

    cards = {
        "sm_61": dict(
            S=s61, C=c61_ctas, clk=clk61, bw_L=bw_l_61,
            t_add=t_add_61, t_mul=t_mul_61,
            smem_th=smem61_th, smem_m=smem61_m, dual=False,
        ),
        "sm_120": dict(
            S=s120, C=c120_ctas, clk=clk120, bw_L=1792.0e9,
            t_add=1.0 / (float(s120) * 128.0 * clk120),
            t_mul=1.0 / (float(s120) * 128.0 * clk120),
            smem_th=smem120_th, smem_m=smem120_th * smem_eff, dual=True,
        ),
    }
    return dict(cards=cards, smem_eff=smem_eff, mix_u=mix_u, s1_pen=s1_pen, s2_pen=s2_pen)


def _wave_u(nw, s_count, c_res, s1_pen, s2_pen):
    m_max = math.ceil(nw / s_count)
    full = (m_max // c_res) * c_res
    rem = m_max % c_res
    if rem == 0:
        eff = float(full)
    elif rem == 1:
        eff = float(full) + s1_pen
    elif rem == 2:
        eff = float(full) + 2.0 * s2_pen
    else:
        eff = float(full + rem)
    return (float(s_count) * eff) / float(nw)


def eval_roofline_row(census, hw, card_key, mode_key, nw=10000, static=False):
    c = hw["cards"][card_key]
    m = census["modes"][mode_key]
    g = census["grid"]
    ppb = census["per_point_bytes"]

    nkq = m["nkq"]
    naq = m["naq"]
    nbins = m["nbins"]
    tail_bins = m["tail_bins"]
    sizeof_real = g["sizeof_real"]
    warp_size = float(g["warp_size"])

    pairs = float(m["sp"]) if static else float(m["dp"])
    loci = float(m["sl"]) if static else float(m["dl"])
    ws = float(m["ws_static"]) if static else float(m["ws"])

    # Exact strict FP32 op counts (docs/measurements/XNL_2RING_ROOFLINE_DRAFT.md §5.1 + live Phase-0/Q_DSCALE xf).
    n_mul = loci * 14.0 + pairs * 8.0 + float(nbins) * 2.0 + float(tail_bins) + float(m["xf_mul"])
    n_add = loci * 9.0 + pairs * 6.0 + float(nbins) * 1.0 + float(m["xf_add"] + m["xf_sfu"])
    fp32 = n_mul + n_add

    smem_outer = (
        float(m["sp"]) * 20.0
        + float(m["r_d"] * 2 + m["r_o"] * 2) * float(naq) * 8.0
        + float(nbins * sizeof_real) * 3.0
        + float(5 * nkq * sizeof_real)
        + float(tail_bins) * 12.0
    )
    smem_bytes = loci * 32.0 + smem_outer

    q_exec = float(ppb["q_exec_state_bytes"]) + float(m["xq"]) + float(m["live"]) / float(nw)
    q_comp = float(ppb["q_comp_state_bytes"]) + float(m["xq"]) + float(m["live"]) / float(nw)
    q_full = float(ppb["q_exec_state_bytes"]) + float(m["xq"]) + float(m["slab"]) / float(nw)

    eta_sm = (float(c["S"]) * float(math.ceil(nw / c["S"]))) / float(nw)
    eta_u = _wave_u(nw, c["S"], c["C"], hw["s1_pen"], hw["s2_pen"])
    if eta_u < eta_sm - 1e-12:
        raise RooflineVerifyError(f"wave factor ordering violation: eta_u={eta_u} < eta_sm={eta_sm}")

    rho_w = (warp_size * ws) / loci
    if rho_w < 1.0 - 1e-12:
        raise RooflineVerifyError(f"warp factor violation: rho_w={rho_w} < 1.0")

    t_dram = q_exec / c["bw_L"]
    t_alu = n_mul * c["t_mul"] + n_add * c["t_add"]
    t_smem = smem_bytes / c["smem_th"]

    h_sec = max(t_dram, t_alu, t_smem)
    l_sec = max(t_dram, t_alu * rho_w, t_smem * rho_w) * eta_sm
    l_lsu_sec = max(l_sec, ((ws * 11.0 + smem_outer / 128.0) / (float(c["S"]) * c["clk"])) * eta_sm)

    t_smem_u = (2.0 * smem_bytes * rho_w) / c["smem_m"]
    t_ldg_u = (ws * 5.0) / (float(c["S"]) * c["clk"] * hw["smem_eff"])
    alu_ops = fp32 * rho_w + (0.0 if c["dual"] else ws * warp_size * 20.0)
    t_alu_u = alu_ops * c["t_add"] * hw["mix_u"]
    t_sync_u = (float(m["sync"]) * warp_size) / (float(c["S"]) * float(c["C"]) * c["clk"])
    t_ds_u = (
        (float(m["dscale_serial_bins"]) * 16.0) / (float(c["S"]) * float(c["C"]) * c["clk"])
        + float(m["xq"]) / c["bw_L"]
        if m["dscale_serial_bins"] > 0
        else 0.0
    )
    u_sec = (t_smem_u + t_ldg_u + t_alu_u + t_dram + t_sync_u + t_ds_u) * eta_u

    vals = (q_exec, q_comp, q_full, fp32, smem_bytes, h_sec, l_sec, l_lsu_sec, u_sec)
    if not all(math.isfinite(v) for v in vals):
        raise RooflineVerifyError(f"{card_key}/{mode_key}: non-finite computed bound")

    return dict(
        Q_exec=q_exec, Q_comp=q_comp, Q_full=q_full, fp32=fp32, smem_bytes=smem_bytes, AI=fp32 / q_exec,
        H=h_sec * 1e6, L=l_sec * 1e6, L_lsu=l_lsu_sec * 1e6, U=u_sec * 1e6,
        eta_sm=eta_sm, eta_u=eta_u, rho_w=rho_w,
        t_dram_us=t_dram * 1e6, t_smem_u_us=t_smem_u * 1e6,
        t_ldg_u_us=t_ldg_u * 1e6, t_alu_u_us=t_alu_u * 1e6, t_sync_u_us=t_sync_u * 1e6,
    )


def _check_s3_and_s4_anchors(census):
    ppb = census["per_point_bytes"]
    for k, exp_v in EXPECTED_S4_STATE.items():
        if ppb[k] != exp_v:
            raise RooflineVerifyError(f"§4 state anchor mismatch {k}: got={ppb[k]} expected={exp_v}")

    exact_keys = (
        "slab", "live", "n_records_total", "n_records_live", "n_records_dead",
        "rings_total", "rings_dead_tail", "rings_krat_skipped", "r_d", "r_o",
        "classes_total", "classes_diag", "classes_off", "classes_live",
        "sp", "sl", "wt", "ws_static",
        "sync_p0", "sync_p1", "sync_p2", "sync_dscale", "sync",
        "kernel_launches", "xq",
    )
    float_keys = ("dp", "dl", "active_warps", "ws")
    for mk in REQUIRED_MODES:
        m = census["modes"][mk]
        exp = EXPECTED_S3_CENSUS[mk]
        for k in exact_keys:
            if m[k] != exp[k]:
                raise RooflineVerifyError(f"§3 census anchor mismatch {mk}.{k}: got={m[k]} expected={exp[k]}")
        for k in float_keys:
            if abs(m[k] - exp[k]) > 1e-9:
                raise RooflineVerifyError(f"§3 census anchor mismatch {mk}.{k}: got={m[k]} expected={exp[k]}")
        for blk in ("xf_p0", "xf_dscale"):
            if m[blk] != exp[blk]:
                raise RooflineVerifyError(f"§3/§8 census anchor mismatch {mk}.{blk}: got={m[blk]} expected={exp[blk]}")
        got_xf_tuple = (m["xf_mul"], m["xf_add"], m["xf_sfu"], m["xf"])
        if got_xf_tuple != exp["xf_tuple"]:
            raise RooflineVerifyError(
                f"§8 xf triple anchor mismatch {mk}: got={got_xf_tuple} expected={exp['xf_tuple']}"
            )


def verify_all(ev, census_raw, crown, c61, measured_t=None, check_anchors=True):
    census = validate_census_doc(ev, census_raw)
    hw = build_card_models(ev, crown, c61)

    cards_crown = _req_dict(ev, crown.get("cards"), "crown.cards")
    sm61_cr = _req_dict(ev, cards_crown.get("sm_61"), "crown.cards.sm_61")
    sm120_cr = _req_dict(ev, cards_crown.get("sm_120"), "crown.cards.sm_120")

    sm61_smem = _req_int(ev, _req_dict(ev, sm61_cr.get("resources"), "sm_61.resources"), "smem_bytes", "sm_61", lo=1)
    sm120_smem = _req_int(ev, _req_dict(ev, sm120_cr.get("resources"), "sm_120.resources"), "smem_bytes", "sm_120", lo=1)
    for mk in REQUIRED_MODES:
        got_smem = census["modes"][mk]["smem_bytes"]
        if got_smem != sm61_smem or got_smem != sm120_smem:
            raise RooflineVerifyError(
                f"SMEM mismatch for {mk}: census={got_smem} vs crown sm_61={sm61_smem} sm_120={sm120_smem}"
            )

    # 0. Exact §3 census + §4 state + §8 xf anchors (B-B1).
    if check_anchors:
        _check_s3_and_s4_anchors(census)

    sm61_sa = _req_dict(ev, sm61_cr.get("standalone"), "sm_61.standalone")
    sm120_sa = _req_dict(ev, sm120_cr.get("standalone"), "sm_120.standalone")
    sm120_e2 = _req_dict(ev, sm120_sa.get("e2_modes_us_per_pt"), "sm_120.standalone.e2_modes_us_per_pt")

    t_table = {
        ("sm_61", "IQ51"): _req_num(ev, sm61_sa, "tworing_us_per_pt", "sm_61.standalone", lo=0.0),
        ("sm_61", "IQ52"): float(PINNED_SM61_E2["IQ52"]),
        ("sm_61", "IQ53"): float(PINNED_SM61_E2["IQ53"]),
        ("sm_120", "IQ51"): _req_num(ev, sm120_sa, "tworing_us_per_pt", "sm_120.standalone", lo=0.0),
        ("sm_120", "IQ52"): _req_num(ev, sm120_e2, "52", "sm_120.e2", lo=0.0),
        ("sm_120", "IQ53"): _req_num(ev, sm120_e2, "53", "sm_120.e2", lo=0.0),
    }
    t120_e2_51 = _req_num(ev, sm120_e2, "51", "sm_120.e2", lo=0.0)
    if measured_t is not None:
        for k, v in measured_t.items():
            if not ev.is_exact_num(v):
                raise RooflineVerifyError(f"measured_t[{k!r}] not finite number")
            t_table[k] = float(v)

    # 1. Primary 6+1 standalone rows + ratio columns (§6.2).
    primary_rows = {}
    for (ck, mk), (eq, eh, el, ell, et, eu) in EXPECTED_PRIMARY.items():
        r = eval_roofline_row(census, hw, ck, mk, nw=10000, static=False)
        tm = t_table[(ck, mk)]
        if not (r["H"] <= r["L"] <= r["L_lsu"] <= tm <= r["U"]):
            raise RooflineVerifyError(
                f"ordering violation {ck}/{mk}: H={r['H']:.6f} L={r['L']:.6f} "
                f"L_lsu={r['L_lsu']:.6f} T={tm:.6f} U={r['U']:.6f}"
            )
        t_over_l = tm / r["L"]
        t_over_llsu = tm / r["L_lsu"]
        u_over_l = r["U"] / r["L"]
        u_over_llsu = r["U"] / r["L_lsu"]
        if check_anchors:
            got_t = (round(r["Q_exec"], 1), round(r["H"], 3), round(r["L"], 3),
                     round(r["L_lsu"], 3), round(tm, 3), round(r["U"], 3))
            exp_t = (eq, eh, el, ell, et, eu)
            if got_t != exp_t:
                raise RooflineVerifyError(f"primary anchor mismatch {ck}/{mk}: got={got_t} expected={exp_t}")
            got_rat = (round(t_over_l, 2), round(t_over_llsu, 2), round(u_over_l, 2), round(u_over_llsu, 2))
            exp_rat = EXPECTED_PRIMARY_RATIOS[(ck, mk)]
            if got_rat != exp_rat:
                raise RooflineVerifyError(f"§6.2 ratio anchor mismatch {ck}/{mk}: got={got_rat} expected={exp_rat}")
        row_out = dict(r)
        row_out["T"] = tm
        row_out["T_over_L"] = t_over_l
        row_out["T_over_L_lsu"] = t_over_llsu
        row_out["U_over_L"] = u_over_l
        row_out["U_over_L_lsu"] = u_over_llsu
        primary_rows[f"{ck}:{mk}"] = row_out

    r120_51 = primary_rows["sm_120:IQ51"]
    if not (r120_51["H"] <= r120_51["L"] <= r120_51["L_lsu"] <= t120_e2_51 <= r120_51["U"]):
        raise RooflineVerifyError(f"ordering violation sm_120/IQ51_e2: T={t120_e2_51}")
    if check_anchors:
        if round(t120_e2_51, 3) != 3.767:
            raise RooflineVerifyError(f"sm_120 IQ51 E2 anchor mismatch: got {round(t120_e2_51, 3)} expected 3.767")
        got_e2_rat = (
            round(t120_e2_51 / r120_51["L"], 2),
            round(t120_e2_51 / r120_51["L_lsu"], 2),
            round(r120_51["U_over_L"], 2),
            round(r120_51["U_over_L_lsu"], 2),
        )
        if got_e2_rat != EXPECTED_PRIMARY_RATIOS[("sm_120", "IQ51_e2")]:
            raise RooflineVerifyError(
                f"§6.2 ratio anchor mismatch sm_120/IQ51_e2: got={got_e2_rat} "
                f"expected={EXPECTED_PRIMARY_RATIOS[('sm_120', 'IQ51_e2')]}"
            )

    # 2. §4 Q_comp/Q_exec/Q_full & §5.2 FP32/SMEM/AI/t_dram anchors + multi-key IQUAD=53 K=57.
    m53 = census["modes"]["IQ53"]
    q_exec_state = float(census["per_point_bytes"]["q_exec_state_bytes"])
    q_comp_state = float(census["per_point_bytes"]["q_comp_state_bytes"])
    q53_k57_b1_exec = q_exec_state + 57.0 * float(m53["live"]) / 10000.0
    q53_k57_b1_comp = q_comp_state + 57.0 * float(m53["live"]) / 10000.0
    q53_k57_b1_full = q_exec_state + 57.0 * float(m53["slab"]) / 10000.0
    q53_k57_b8_exec = q_exec_state + 57.0 * float(m53["live"]) / 80000.0
    q53_k57_b8_full = q_exec_state + 57.0 * float(m53["slab"]) / 80000.0

    regime_rows = {}
    for mk in REQUIRED_MODES:
        r61 = primary_rows[f"sm_61:{mk}"]
        r120 = primary_rows[f"sm_120:{mk}"]
        regime_rows[mk] = dict(
            Q_exec=r61["Q_exec"], Q_comp=r61["Q_comp"], Q_full=r61["Q_full"],
            fp32_M=r61["fp32"] / 1e6, smem_MB=r61["smem_bytes"] / 1e6, AI=r61["AI"],
            t_dram_sm61_us=r61["t_dram_us"], t_dram_sm120_us=r120["t_dram_us"],
        )
        if check_anchors:
            got_q = (round(r61["Q_exec"], 1), round(r61["Q_comp"], 1), round(r61["Q_full"], 1))
            if got_q != EXPECTED_S4_Q[mk]:
                raise RooflineVerifyError(f"§4 Q breakdown anchor mismatch {mk}: got={got_q} expected={EXPECTED_S4_Q[mk]}")
            got_reg = (
                round(r61["fp32"] / 1e6, 2), round(r61["smem_bytes"] / 1e6, 2),
                round(r61["AI"]), round(r61["t_dram_us"], 4), round(r120["t_dram_us"], 4),
            )
            if got_reg != EXPECTED_S5_REGIME[mk]:
                raise RooflineVerifyError(
                    f"§5.2 regime anchor mismatch {mk}: got={got_reg} expected={EXPECTED_S5_REGIME[mk]}"
                )

    r53_61 = primary_rows["sm_61:IQ53"]
    k57_ai = r53_61["fp32"] / q53_k57_b1_exec
    k57_td61 = (q53_k57_b1_exec / hw["cards"]["sm_61"]["bw_L"]) * 1e6
    k57_td120 = (q53_k57_b1_exec / hw["cards"]["sm_120"]["bw_L"]) * 1e6
    regime_rows["IQ53_K57"] = dict(
        Q_exec=q53_k57_b1_exec, Q_comp=q53_k57_b1_comp, Q_full=q53_k57_b1_full,
        fp32_M=r53_61["fp32"] / 1e6, smem_MB=r53_61["smem_bytes"] / 1e6, AI=k57_ai,
        t_dram_sm61_us=k57_td61, t_dram_sm120_us=k57_td120,
    )
    if check_anchors:
        if (round(q53_k57_b1_exec, 1) != 16630.8 or round(q53_k57_b1_comp, 1) != 16614.8
                or round(q53_k57_b1_full, 1) != 16935.6 or round(q53_k57_b8_exec, 1) != 9908.3
                or round(q53_k57_b8_full, 1) != 9946.4):
            raise RooflineVerifyError("multi-key IQ53 K=57 anchor mismatch")
        got_k57_reg = (
            round(r53_61["fp32"] / 1e6, 2), round(r53_61["smem_bytes"] / 1e6, 2),
            round(k57_ai), round(k57_td61, 4), round(k57_td120, 4),
        )
        if got_k57_reg != EXPECTED_S5_REGIME["IQ53_K57"]:
            raise RooflineVerifyError(
                f"§5.2 regime anchor mismatch IQ53_K57: got={got_k57_reg} expected={EXPECTED_S5_REGIME['IQ53_K57']}"
            )

    # 3. Static worst-case rows (§6.3, using live exact ws_static).
    static_rows = {}
    for (ck, mk), (efp, esm, eh, el, ell, eu) in EXPECTED_STATIC.items():
        r = eval_roofline_row(census, hw, ck, mk, nw=10000, static=True)
        dyn = primary_rows[f"{ck}:{mk}"]
        if not (r["H"] <= r["L"] <= r["L_lsu"] <= r["U"]):
            raise RooflineVerifyError(f"static ordering violation {ck}/{mk}")
        if not (r["L"] > dyn["L"] and r["U"] > dyn["U"]):
            raise RooflineVerifyError(f"static worst-case must exceed dynamic mean for {ck}/{mk}")
        if check_anchors:
            got_s = (
                round(r["fp32"] / 1e6, 2), round(r["smem_bytes"] / 1e6, 2),
                round(r["H"], 3), round(r["L"], 3), round(r["L_lsu"], 3), round(r["U"], 3),
            )
            exp_s = (efp, esm, eh, el, ell, eu)
            if got_s != exp_s:
                raise RooflineVerifyError(f"static anchor mismatch {ck}/{mk}: got={got_s} expected={exp_s}")
        static_rows[f"{ck}:{mk}"] = r

    # 4. Active width & batch scaling rows (§6.4, all 12 rows on both cards).
    width_rows = []
    for row in EXPECTED_WIDTH:
        npts, batch, eq, *rest = row
        nw = npts * batch
        r61 = eval_roofline_row(census, hw, "sm_61", "IQ51", nw=nw, static=False)
        r120 = eval_roofline_row(census, hw, "sm_120", "IQ51", nw=nw, static=False)
        for ck_tag, rr in (("sm_61", r61), ("sm_120", r120)):
            if not (rr["H"] <= rr["L"] <= rr["L_lsu"] <= rr["U"]):
                raise RooflineVerifyError(f"width ordering violation {ck_tag} nw={nw}")
        if check_anchors:
            got_w = (
                round(r61["Q_exec"], 1),
                round(r61["eta_sm"], 3), round(r61["eta_u"], 3),
                round(r61["L"], 3), round(r61["L_lsu"], 3), round(r61["U"], 3),
                round(r120["eta_sm"], 3), round(r120["eta_u"], 3),
                round(r120["L"], 3), round(r120["L_lsu"], 3), round(r120["U"], 3),
            )
            exp_w = (eq, *rest)
            if got_w != exp_w:
                raise RooflineVerifyError(f"width anchor mismatch N={npts} B={batch}: got={got_w} expected={exp_w}")
        width_rows.append(dict(
            N_pts=npts, B=batch, N_work=nw, Q_exec=r61["Q_exec"],
            sm_61=dict(eta_sm=r61["eta_sm"], eta_u=r61["eta_u"], L=r61["L"], L_lsu=r61["L_lsu"], U=r61["U"]),
            sm_120=dict(eta_sm=r120["eta_sm"], eta_u=r120["eta_u"], L=r120["L"], L_lsu=r120["L_lsu"], U=r120["U"]),
        ))

    # 5. Hosted M1-POS 100x100 receipt checks directly from xnl_crown.json (§6.5; B-N2).
    e2e61 = _req_dict(ev, sm61_cr.get("e2e_100x100"), "sm_61.e2e_100x100")
    e2e120 = _req_dict(ev, sm120_cr.get("e2e_100x100"), "sm_120.e2e_100x100")
    h61_us = _req_num(ev, e2e61, "hoist_m1pos_us_per_pt", "sm_61.e2e", lo=0.0)
    h120_us = _req_num(ev, e2e120, "hoist_m1pos_us_per_pt", "sm_120.e2e", lo=0.0)
    if check_anchors:
        if round(h61_us, 3) != 39.638 or round(h120_us, 3) != 6.586:
            raise RooflineVerifyError(f"hosted M1-POS 100x100 anchor mismatch: sm_61={h61_us:.3f} sm_120={h120_us:.3f}")

    return dict(
        regime_rows=regime_rows,
        primary_rows=primary_rows,
        sm_120_iq51_e2_us_per_pt=t120_e2_51,
        static_rows=static_rows,
        width_rows=width_rows,
        multikey_iq53=dict(
            K=57,
            b1_q_exec=q53_k57_b1_exec, b1_q_comp=q53_k57_b1_comp, b1_q_full=q53_k57_b1_full,
            b8_g1_q_exec=q53_k57_b8_exec, b8_g1_q_full=q53_k57_b8_full,
        ),
        hosted_checks=dict(
            e2e_100x100_sm61_us_per_pt=h61_us,
            e2e_100x100_sm120_us_per_pt=h120_us,
        ),
    )


def run_selftest(ev, census_bin, census_doc, crown, c61, measured_t):
    probes = []

    def expect_fail(label, fn, expect_substr):
        try:
            fn()
        except (RooflineVerifyError, ev.StrictJSONError, ev.EvidenceError) as exc:
            msg = str(exc)
            if expect_substr not in msg:
                raise RuntimeError(
                    f"selftest probe {label!r}: failed with unexpected error {msg!r} (expected substring {expect_substr!r})"
                )
            probes.append(dict(probe=label, status="PASS", rejected_with=msg[:160]))
            return
        raise RuntimeError(f"selftest probe {label!r}: expected fail-closed rejection, but succeeded!")

    # 1. C++ binary built-in --selftest (includes CPU 2-ring smoke across IQ51/52/53).
    out_st = _run_census_bin(census_bin, selftest=True)
    st_doc = ev.loads_strict(out_st)
    if st_doc != census_doc:
        raise RuntimeError("selftest: --selftest JSON output differed from standard run")
    probes.append(dict(probe="cpp_census_selftest_and_determinism", status="PASS"))

    # 2. Positive verification pass.
    verify_all(ev, census_doc, crown, c61, measured_t=measured_t, check_anchors=True)
    probes.append(dict(probe="positive_full_verify", status="PASS"))

    # 3a. Mutated census JSON: dp (incoherent + coherent).
    m_dp_inc = copy.deepcopy(census_doc)
    m_dp_inc["modes"]["IQ51"]["dp"] += 1.0
    expect_fail("mutate_dp_incoherent", lambda: verify_all(ev, m_dp_inc, crown, c61, measured_t), "dp_sum16")

    m_dp_coh = copy.deepcopy(census_doc)
    m_dp_coh["modes"]["IQ51"]["dp_sum16"] += 160000
    m_dp_coh["modes"]["IQ51"]["dp"] = m_dp_coh["modes"]["IQ51"]["dp_sum16"] / 16.0
    expect_fail("mutate_dp_coherent", lambda: verify_all(ev, m_dp_coh, crown, c61, measured_t), "census anchor mismatch IQ51.dp")

    # 3b. Mutated census JSON: ws & ws_static (coherent).
    m_ws = copy.deepcopy(census_doc)
    m_ws["modes"]["IQ51"]["ws_sum16"] += 16000
    m_ws["modes"]["IQ51"]["ws"] = m_ws["modes"]["IQ51"]["ws_sum16"] / 16.0
    expect_fail("mutate_ws_coherent", lambda: verify_all(ev, m_ws, crown, c61, measured_t), "census anchor mismatch IQ51.ws")

    m_wss = copy.deepcopy(census_doc)
    m_wss["modes"]["IQ51"]["ws_static"] += 500
    expect_fail("mutate_ws_static", lambda: verify_all(ev, m_wss, crown, c61, measured_t), "census anchor mismatch IQ51.ws_static")

    # 3c. Mutated census JSON: sync (incoherent + coherent).
    m_sync_inc = copy.deepcopy(census_doc)
    m_sync_inc["modes"]["IQ51"]["sync"] += 1
    expect_fail("mutate_sync_incoherent", lambda: verify_all(ev, m_sync_inc, crown, c61, measured_t), "phase sum")

    m_sync_coh = copy.deepcopy(census_doc)
    m_sync_coh["modes"]["IQ51"]["sync_p1"] += 1000
    m_sync_coh["modes"]["IQ51"]["sync"] += 1000
    expect_fail("mutate_sync_coherent", lambda: verify_all(ev, m_sync_coh, crown, c61, measured_t), "census anchor mismatch IQ51.sync_p1")

    # 3d. Mutated census JSON: xf (incoherent + large coherent + subtle per-class mul/add/div mutants, B-B1).
    m_xf_inc = copy.deepcopy(census_doc)
    m_xf_inc["modes"]["IQ51"]["xf"] += 1
    expect_fail("mutate_xf_incoherent", lambda: verify_all(ev, m_xf_inc, crown, c61, measured_t), "xf total mismatch")

    m_xf_coh = copy.deepcopy(census_doc)
    m_xf_coh["modes"]["IQ51"]["xf_p0"]["mul"] += 5000000
    m_xf_coh["modes"]["IQ51"]["xf_p0"]["total"] += 5000000
    m_xf_coh["modes"]["IQ51"]["xf_mul"] += 5000000
    m_xf_coh["modes"]["IQ51"]["xf"] += 5000000
    expect_fail("mutate_xf_coherent", lambda: verify_all(ev, m_xf_coh, crown, c61, measured_t), "census anchor mismatch IQ51.xf_p0")

    m_xf_horner = copy.deepcopy(census_doc)
    m_xf_horner["modes"]["IQ53"]["xf_p0"]["mul"] -= 10
    m_xf_horner["modes"]["IQ53"]["xf_p0"]["total"] -= 10
    m_xf_horner["modes"]["IQ53"]["xf_mul"] -= 10
    m_xf_horner["modes"]["IQ53"]["xf"] -= 10
    expect_fail("mutate_xf_p0_horner_mul", lambda: verify_all(ev, m_xf_horner, crown, c61, measured_t),
                "census anchor mismatch IQ53.xf_p0")

    m_xf_div = copy.deepcopy(census_doc)
    m_xf_div["modes"]["IQ52"]["xf_dscale"]["div"] -= 2
    m_xf_div["modes"]["IQ52"]["xf_dscale"]["total"] -= 2
    m_xf_div["modes"]["IQ52"]["xf_sfu"] -= 2
    m_xf_div["modes"]["IQ52"]["xf"] -= 2
    expect_fail("mutate_xf_dscale_div", lambda: verify_all(ev, m_xf_div, crown, c61, measured_t),
                "census anchor mismatch IQ52.xf_dscale")

    m_xf_add = copy.deepcopy(census_doc)
    m_xf_add["modes"]["IQ52"]["xf_dscale"]["add"] -= 2
    m_xf_add["modes"]["IQ52"]["xf_dscale"]["total"] -= 2
    m_xf_add["modes"]["IQ52"]["xf_add"] -= 2
    m_xf_add["modes"]["IQ52"]["xf"] -= 2
    expect_fail("mutate_xf_dscale_add", lambda: verify_all(ev, m_xf_add, crown, c61, measured_t),
                "census anchor mismatch IQ52.xf_dscale")

    # 3e. Mutated census JSON: live, wt, classes, rings, records, active_warps, kernel_launches, §4 state (B-B1).
    m_live_inc = copy.deepcopy(census_doc)
    m_live_inc["modes"]["IQ51"]["live"] -= 48
    expect_fail("mutate_live_incoherent", lambda: verify_all(ev, m_live_inc, crown, c61, measured_t), "slab/live/record")

    m_live_coh = copy.deepcopy(census_doc)
    m_live_coh["modes"]["IQ51"]["n_records_dead"] += 1000
    m_live_coh["modes"]["IQ51"]["n_records_live"] -= 1000
    m_live_coh["modes"]["IQ51"]["live"] -= 1000 * 48
    expect_fail("mutate_live_coherent", lambda: verify_all(ev, m_live_coh, crown, c61, measured_t), "census anchor mismatch IQ51.live")

    m_wt = copy.deepcopy(census_doc)
    m_wt["modes"]["IQ51"]["wt"] = (m_wt["modes"]["IQ51"]["wt"] * 3) // 2
    expect_fail("mutate_wt", lambda: verify_all(ev, m_wt, crown, c61, measured_t), "census anchor mismatch IQ51.wt")

    m_cls = copy.deepcopy(census_doc)
    delta_c = m_cls["modes"]["IQ51"]["classes_diag"]
    m_cls["modes"]["IQ51"]["classes_diag"] += delta_c
    m_cls["modes"]["IQ51"]["classes_live"] += delta_c
    m_cls["modes"]["IQ51"]["classes_total"] += delta_c
    expect_fail("mutate_classes", lambda: verify_all(ev, m_cls, crown, c61, measured_t), "census anchor mismatch IQ51.classes_total")

    m_rings = copy.deepcopy(census_doc)
    m_rings["modes"]["IQ51"]["rings_dead_tail"] += 9
    m_rings["modes"]["IQ51"]["rings_total"] += 9
    expect_fail("mutate_rings_total", lambda: verify_all(ev, m_rings, crown, c61, measured_t), "census anchor mismatch IQ51.rings_total")

    m_recs = copy.deepcopy(census_doc)
    m_recs["modes"]["IQ51"]["n_records_live"] += 5000
    m_recs["modes"]["IQ51"]["n_records_total"] += 5000
    expect_fail("mutate_n_records", lambda: verify_all(ev, m_recs, crown, c61, measured_t), "census anchor mismatch IQ51.n_records_total")

    m_aw = copy.deepcopy(census_doc)
    m_aw["modes"]["IQ51"]["active_warps_sum16"] //= 2
    m_aw["modes"]["IQ51"]["active_warps"] = m_aw["modes"]["IQ51"]["active_warps_sum16"] / 16.0
    expect_fail("mutate_active_warps", lambda: verify_all(ev, m_aw, crown, c61, measured_t), "census anchor mismatch IQ51.active_warps")

    m_kl = copy.deepcopy(census_doc)
    m_kl["modes"]["IQ51"]["kernel_launches"] *= 3
    expect_fail("mutate_kernel_launches", lambda: verify_all(ev, m_kl, crown, c61, measured_t), "census anchor mismatch IQ51.kernel_launches")

    m_qst = copy.deepcopy(census_doc)
    m_qst["per_point_bytes"]["work_events_bytes"] += 4
    m_qst["per_point_bytes"]["q_exec_state_bytes"] += 4
    expect_fail("mutate_q_exec_state_bytes", lambda: verify_all(ev, m_qst, crown, c61, measured_t), "§4 state anchor mismatch")

    # 3f. Mutated smem_bytes (contract formula + crown mismatch).
    m_smem = copy.deepcopy(census_doc)
    m_smem["modes"]["IQ51"]["smem_bytes"] += 16
    expect_fail("mutate_smem_bytes_contract", lambda: verify_all(ev, m_smem, crown, c61, measured_t), "contract formula")

    m_crown_smem = copy.deepcopy(crown)
    m_crown_smem["cards"]["sm_61"]["resources"]["smem_bytes"] += 16
    expect_fail("mutate_smem_bytes_vs_crown", lambda: verify_all(ev, census_doc, m_crown_smem, c61, measured_t),
                "SMEM mismatch")

    # 3g. Downstream §5.2 regime, §6.2 primary/ratio, and §6.5 hosted assertions (live census unchanged).
    m_c61_bw = copy.deepcopy(c61)
    m_c61_bw["derived"]["bw_star_bytes_per_s"] *= 1.004
    expect_fail("mutate_c61_bw_star_s52", lambda: verify_all(ev, census_doc, crown, m_c61_bw, measured_t),
                "§5.2 regime anchor mismatch")

    m_c61_sm = copy.deepcopy(c61)
    m_c61_sm["derived"]["bw_shared_bytes_per_s"] *= 1.1
    expect_fail("mutate_c61_bw_shared_s62", lambda: verify_all(ev, census_doc, crown, m_c61_sm, measured_t),
                "primary anchor mismatch")

    m_t_nudge = dict(measured_t) if measured_t is not None else {}
    m_t_nudge[("sm_61", "IQ51")] = 36.66
    expect_fail("mutate_t61_inside_bounds", lambda: verify_all(ev, census_doc, crown, c61, m_t_nudge),
                "primary anchor mismatch")

    m_hosted = copy.deepcopy(crown)
    m_hosted["cards"]["sm_61"]["e2e_100x100"]["hoist_m1pos_us_per_pt"] += 0.5
    expect_fail("mutate_hosted_100x100_crown", lambda: verify_all(ev, census_doc, m_hosted, c61, measured_t),
                "hosted M1-POS 100x100 anchor mismatch")

    # 4. Ordering violations (H <= L <= L_lsu <= T <= U).
    bad_t_low = dict(measured_t) if measured_t is not None else {}
    bad_t_low[("sm_61", "IQ51")] = 5.0
    expect_fail("ordering_T_below_L_lsu", lambda: verify_all(ev, census_doc, crown, c61, bad_t_low, check_anchors=False),
                "ordering violation")

    bad_t_high = dict(measured_t) if measured_t is not None else {}
    bad_t_high[("sm_120", "IQ51")] = 99.0
    expect_fail("ordering_T_above_U", lambda: verify_all(ev, census_doc, crown, c61, bad_t_high, check_anchors=False),
                "ordering violation")

    m_rho = copy.deepcopy(census_doc)
    m_rho["modes"]["IQ51"]["ws_sum16"] = 16000
    m_rho["modes"]["IQ51"]["ws"] = 1000.0
    expect_fail("ordering_rho_w_below_1", lambda: verify_all(ev, m_rho, crown, c61, measured_t, check_anchors=False),
                "rho_w < 1.0")

    # 5. Strict JSON non-finite literals & overflow (E23) on realistic census JSON text.
    ws_tok = f'"ws": {census_doc["modes"]["IQ51"]["ws"]}'
    if ws_tok not in out_st:
        raise RuntimeError(f"selftest: expected token {ws_tok!r} in census JSON")
    expect_fail("json_nan_literal", lambda: ev.loads_strict(out_st.replace(ws_tok, '"ws": NaN', 1)), "non-finite")
    expect_fail("json_inf_literal", lambda: ev.loads_strict(out_st.replace(ws_tok, '"ws": Infinity', 1)), "non-finite")
    expect_fail("json_ninf_literal", lambda: ev.loads_strict(out_st.replace(ws_tok, '"ws": -Infinity', 1)), "non-finite")
    expect_fail("json_overflow_1e309", lambda: ev.loads_strict(out_st.replace(ws_tok, '"ws": 1e309', 1)), "non-finite")

    # 6. Duplicate JSON keys at top level & nested inside census JSON (E23).
    expect_fail("json_dup_top_key", lambda: ev.loads_strict('{"schema": "a", "schema": "b"}'), "duplicate")
    expect_fail("json_dup_nested_key",
                lambda: ev.loads_strict(out_st.replace(ws_tok, f'{ws_tok}, "ws": 1.0', 1)),
                "duplicate")

    # 7. Missing / extra mode refusal.
    m_miss = copy.deepcopy(census_doc)
    del m_miss["modes"]["IQ53"]
    expect_fail("missing_mode_IQ53", lambda: verify_all(ev, m_miss, crown, c61, measured_t), "missing=['IQ53']")

    m_extra = copy.deepcopy(census_doc)
    m_extra["modes"]["IQ54"] = copy.deepcopy(m_extra["modes"]["IQ53"])
    expect_fail("extra_mode_IQ54", lambda: verify_all(ev, m_extra, crown, c61, measured_t), "extra=['IQ54']")

    # 8. Exact-int bool-type rejection (E31 c).
    m_bool = copy.deepcopy(census_doc)
    m_bool["modes"]["IQ51"]["sync"] = True
    expect_fail("bool_as_int_sync", lambda: verify_all(ev, m_bool, crown, c61, measured_t), "expected exact int")

    return probes


def _resolve_sm61_e2(ev, explicit_path):
    if explicit_path is not None:
        p = pathlib.Path(explicit_path)
        doc, raw = ev.load_strict_bytes(str(p))
        d = _req_dict(ev, doc, "e2_final")
        return (
            {
                ("sm_61", "IQ52"): _req_num(ev, d, "iq52_10m_us_per_pt", "e2_final", lo=0.0),
                ("sm_61", "IQ53"): _req_num(ev, d, "iq53_10m_us_per_pt", "e2_final", lo=0.0),
            },
            dict(source="file", path=str(p), sha256=ev.sha256_bytes(raw)),
        )
    swg_data = pathlib.Path(os.environ.get("SWG_DATA", str(pathlib.Path.home() / "src" / "swan_gpu_data")))
    cand = swg_data / "xnl-strict-core" / "e2_final.json"
    if cand.is_file():
        doc, raw = ev.load_strict_bytes(str(cand))
        d = _req_dict(ev, doc, "e2_final")
        return (
            {
                ("sm_61", "IQ52"): _req_num(ev, d, "iq52_10m_us_per_pt", "e2_final", lo=0.0),
                ("sm_61", "IQ53"): _req_num(ev, d, "iq53_10m_us_per_pt", "e2_final", lo=0.0),
            },
            dict(source="file", path=str(cand), sha256=ev.sha256_bytes(raw)),
        )
    return (
        {
            ("sm_61", "IQ52"): float(PINNED_SM61_E2["IQ52"]),
            ("sm_61", "IQ53"): float(PINNED_SM61_E2["IQ53"]),
        },
        dict(source="pinned_draft_receipt", note="e2_final.json:11-12"),
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description="Strict CPU-only roofline verifier for SWAN_GPU XNL 2-Ring.")
    ap.add_argument("--repo", default=None, help="Repository root (default: inferred from script location)")
    ap.add_argument("--bin", dest="census_bin", default=None, help="Pre-compiled xnl_2ring_census binary")
    ap.add_argument("--cxx", default=None, help="C++17 compiler override when compiling xnl_2ring_census.cpp")
    ap.add_argument("--sm61-e2", default=None, help="Optional path to sm_61 e2_final.json")
    ap.add_argument("--receipt", default=None, help="Optional output receipt JSON path")
    ap.add_argument("--selftest", action="store_true", help="Run full positive + fail-closed mutation self-test")
    args = ap.parse_args(argv)

    repo_root = (
        pathlib.Path(args.repo).resolve()
        if args.repo
        else pathlib.Path(__file__).resolve().parents[2]
    )
    ev = _load_evidence_lib(repo_root)

    crown_path = repo_root / "docs" / "site" / "data" / "xnl_crown.json"
    c61_path = repo_root / "tests" / "perf" / "constants_nvidia_geforce_gtx_1080_ti.json"
    crown, crown_raw = ev.load_strict_bytes(str(crown_path))
    c61, c61_raw = ev.load_strict_bytes(str(c61_path))
    sm61_e2_t, sm61_e2_meta = _resolve_sm61_e2(ev, args.sm61_e2)

    def _execute_with_bin(bin_path):
        census_stdout = _run_census_bin(bin_path, selftest=False)
        census_doc = ev.loads_strict(census_stdout)
        result = verify_all(ev, census_doc, crown, c61, measured_t=sm61_e2_t, check_anchors=True)
        probes = None
        if args.selftest:
            probes = run_selftest(ev, bin_path, census_doc, crown, c61, sm61_e2_t)
        return census_doc, result, probes

    if args.census_bin:
        bin_path = pathlib.Path(args.census_bin).resolve()
        if not bin_path.is_file() or not os.access(bin_path, os.X_OK):
            raise RuntimeError(f"--bin is not an executable file: {bin_path}")
        census_doc, result, probes = _execute_with_bin(bin_path)
        build_mode = "provided_bin"
    else:
        with tempfile.TemporaryDirectory(prefix="swg_xnl_census_") as tmpdir:
            bin_path = _compile_census_bin(repo_root, tmpdir, args.cxx)
            census_doc, result, probes = _execute_with_bin(bin_path)
        build_mode = "compiled_tempdir"

    hashed_files = {
        "tools/roof/xnl_2ring_census.cpp": repo_root / "tools" / "roof" / "xnl_2ring_census.cpp",
        "tools/roof/verify_xnl_2ring_roofline.py": repo_root / "tools" / "roof" / "verify_xnl_2ring_roofline.py",
        "src/phys/xnl/xnl_plan_build.h": repo_root / "src" / "phys/xnl/xnl_plan_build.h",
        "src/phys/xnl/xnl_plan_contract.h": repo_root / "src" / "phys/xnl/xnl_plan_contract.h",
        "src/phys/xnl/xnl_2ring.h": repo_root / "src" / "phys/xnl/xnl_2ring.h",
        "src/phys/xnl/xnl_2ring_cuda.cuh": repo_root / "src" / "phys/xnl/xnl_2ring_cuda.cuh",
        "src/phys/xnl/xnl_eval.h": repo_root / "src" / "phys/xnl/xnl_eval.h",
        "tests/xnl/bench_xnl_2ring.cu": repo_root / "tests" / "xnl" / "bench_xnl_2ring.cu",
    }
    source_sha256 = {rel: ev.sha256_file(str(p)) for rel, p in hashed_files.items()}
    source_sha256["docs/site/data/xnl_crown.json"] = ev.sha256_bytes(crown_raw)
    source_sha256["tests/perf/constants_nvidia_geforce_gtx_1080_ti.json"] = ev.sha256_bytes(c61_raw)

    receipt = dict(
        schema="swg-xnl-2ring-roofline-verify/1",
        status="PASS",
        build_mode=build_mode,
        sm61_e2_provenance=sm61_e2_meta,
        source_sha256=source_sha256,
        census=census_doc,
        tables=result,
    )
    if probes is not None:
        receipt["selftest"] = dict(passed=len(probes), total=len(probes), probes=probes)

    if args.receipt:
        rcpt_path = pathlib.Path(args.receipt)
        rcpt_path.parent.mkdir(parents=True, exist_ok=True)
        ev.atomic_dump_json(receipt, str(rcpt_path))

    st_msg = f", selftest={len(probes)}/{len(probes)} PASS" if probes is not None else ""
    print(
        f"XNL_2RING_ROOFLINE VERIFY PASS (mode={build_mode}, s3_census=3, s4_q=3+5, s5_regime=4, "
        f"primary=6+1+ratios, static=4, width=12x2, hosted_100x100=2{st_msg})"
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RooflineVerifyError, RuntimeError, OSError, ValueError) as exc:
        print(f"XNL_2RING_ROOFLINE VERIFY FAIL: {exc}", file=sys.stderr)
        raise SystemExit(1)
