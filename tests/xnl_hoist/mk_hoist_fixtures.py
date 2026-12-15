#!/usr/bin/env python3
"""Fixture generator & oracle/capsule runner for Lane B (xnl-hoist-wire).

Stages pinned m5_xnl_wrt51/52/53 plus targeted XNL hoisting corner decks covering:
  - active EMAX rescale (ETOT > EMAX on first visit)
  - active URSELL flip (URSELL < PTRIAD(3) hoisted vs >= PTRIAD(3) skipped)
  - MODE STAT ONED (F_3/F_4 empty)
  - MODE NONSTAT (NSTATC=1, 3-step chain)
  - INIT HOTSTART (ICOND=4, LPREDT=false on iter 1)
  - LPREDT cold-start without PRECOR (iter 1 in-level -> iter 2+ hoisted in S2)
  - COORD CARTESIAN REPEATING (KREPTX != 0, stays in-level in S2)
  - M1-POS GEN3 WESTHUYSEN + IQUAD=51/52/53 (PRECOR iter 1->2+ hoisted kSmemMemnl4)
  - M1-POS ICOND=4 + IQUAD=53 (B=1 and B=4/8 mixed batch with G=B & active_cases[])

Every deck is executed through:
  1. Pinned serial SWAN 41.51 oracle (SHA-256 bbd80445...) -> swg_final.hot
  2. Validation hosted SWAN (val/host/swangpu, SWG_BACKEND=cpu) -> cap/pre.000*.swgc
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys

PINNED_ORACLE_SHA256 = "bbd80445984023a905c26d6f2c684ad087bd3afe2ff33cab4f0aeef397c7302f"
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_cmd(cmd, cwd, env=None, timeout_s=180):
    p = subprocess.run(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    return p.returncode, p.stdout, p.stderr


def fmt_grid(nx, ny, fn):
    lines = []
    for iy in range(ny):
        row = " ".join(f"{fn(ix, iy):.4f}" for ix in range(nx))
        lines.append(row)
    return "\n".join(lines) + "\n"


def fmt_wind(nx, ny, ux, uy):
    u_block = fmt_grid(nx, ny, lambda ix, iy: ux)
    v_block = fmt_grid(nx, ny, lambda ix, iy: uy)
    return u_block + v_block


def dump_and_oracle(dst, swangpu, oracle, expected_caps, label):
    os.makedirs(os.path.join(dst, "cap"), exist_ok=True)
    hot_path = os.path.join(dst, "swg_final.hot")
    if os.path.exists(hot_path):
        os.unlink(hot_path)
    rc, out, err = run_cmd([oracle], cwd=dst, timeout_s=180)
    if rc != 0 or not os.path.exists(hot_path):
        raise RuntimeError(f"oracle failed for {label} (rc={rc}):\n{out[-500:]}\n{err[-500:]}")
    hot_sha = sha256_file(hot_path)

    env_sw = dict(os.environ)
    env_sw["SWG_BACKEND"] = "cpu"
    env_sw["SWG_CAPSULE"] = os.path.join(dst, "cap", "pre")
    env_sw["SWG_CAPSULE_MAX"] = str(expected_caps + 4)
    # Remove swangpu's hotfile rewrite collision by preserving oracle hotfile as ref_final.hot
    ref_hot = os.path.join(dst, "ref_final.hot")
    shutil.copy2(hot_path, ref_hot)
    rc, out, err = run_cmd([swangpu], cwd=dst, env=env_sw, timeout_s=180)
    if rc != 0:
        raise RuntimeError(f"swangpu failed for {label} (rc={rc}):\n{out[-500:]}\n{err[-500:]}")
    caps = sorted(
        os.path.join(dst, "cap", f)
        for f in os.listdir(os.path.join(dst, "cap"))
        if f.startswith("pre.") and f.endswith(".swgc")
    )
    if len(caps) != expected_caps:
        raise RuntimeError(f"capsule count mismatch for {label}: got {len(caps)}, expected {expected_caps}")
    return caps, ref_hot, hot_sha


def stage_pinned_case(name, work_dir, swangpu, oracle):
    cdir = os.path.join(REPO_ROOT, "tests", "cases", name)
    with open(os.path.join(cdir, "case.json"), "r", encoding="utf-8") as f:
        cj = json.load(f)
    dst = os.path.join(work_dir, name)
    if os.path.exists(dst):
        shutil.rmtree(dst)
    os.makedirs(dst, exist_ok=True)
    for inp in cj["inputs"]:
        shutil.copy2(os.path.join(REPO_ROOT, inp["src"]), os.path.join(dst, inp["name"]))
    shutil.copy2(os.path.join(cdir, cj["deck"]), os.path.join(dst, "INPUT"))
    caps, ref_hot, hot_sha = dump_and_oracle(dst, swangpu, oracle, 1, name)
    exp_hot_sha = cj["reference"]["outputs"]["swg_final.hot"]
    if hot_sha != exp_hot_sha:
        raise RuntimeError(f"pinned hot sha mismatch for {name}: {hot_sha} != {exp_hot_sha}")
    return {"name": name, "caps": caps, "hot": ref_hot, "hot_sha256": hot_sha}


def write_case_files(dst, files, input_txt):
    if os.path.exists(dst):
        shutil.rmtree(dst)
    os.makedirs(dst, exist_ok=True)
    for fname, content in files.items():
        with open(os.path.join(dst, fname), "w", encoding="utf-8") as f:
            f.write(content)
    with open(os.path.join(dst, "INPUT"), "w", encoding="utf-8") as f:
        f.write(input_txt)


def build_all(work_dir, swangpu, oracle):
    ora_sha = sha256_file(oracle)
    if ora_sha != PINNED_ORACLE_SHA256:
        raise RuntimeError(f"oracle sha256 mismatch: {ora_sha} != {PINNED_ORACLE_SHA256}")
    os.makedirs(work_dir, exist_ok=True)

    manifest = {"oracle_sha256": ora_sha, "s2_cases": [], "m1pos_cases": []}

    # 1-3: Pinned m5_xnl_wrt51/52/53
    for name, perms, mut, hook in [
        ("m5_xnl_wrt51", 0, False, False),
        ("m5_xnl_wrt52", 0, False, False),
        ("m5_xnl_wrt53", 3, True, True),
    ]:
        rec = stage_pinned_case(name, work_dir, swangpu, oracle)
        rec.update({"perms": perms, "test_mutants": mut, "test_hook": hook})
        manifest["s2_cases"].append(rec)

    # 4: Active EMAX rescale (tall swell over steep shoal with mild alpha=0.2 breaking -> ETOT > EMAX fires strongly!)
    dst = os.path.join(work_dir, "xnl_emax_active")
    emax_depths = [14.0, 8.0, 3.0, 1.2, 0.45, 0.28, 0.20]
    write_case_files(
        dst,
        {
            "emax.bot": fmt_grid(7, 5, lambda ix, iy: emax_depths[ix]),
            "emax.wnd": fmt_wind(7, 5, 6.0, 1.0),
        },
        """PROJ 'xnlemax' 'H1'
CGRID 0. 0. 0. 600. 400. 6 4 CIRCLE 24 0.05 0.50 14
INPGRID BOTTOM 0. 0. 0. 6 4 100. 100.
READINP BOTTOM 1. 'emax.bot' 3 0 FREE
INPGRID WIND 0. 0. 0. 6 4 100. 100.
READINP WIND 1. 'emax.wnd' 3 0 FREE
BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES
BOUNDSPEC SIDE W CCW CONSTANT PAR 3.2 12.0 0. 20.
GEN3 KOMEN 2.36E-5 3.02E-3 DRAG WU
QUAD 53
BREAKING CONSTANT 0.2 0.73
NUM STOPC 0.005 0.01 0.005 99.5 STAT 3
COMPUTE
HOTFILE 'swg_final.hot' UNFORMATTED
STOP
""",
    )
    caps, ref_hot, hot_sha = dump_and_oracle(dst, swangpu, oracle, 1, "xnl_emax_active")
    manifest["s2_cases"].append({
        "name": "xnl_emax_active",
        "caps": caps,
        "hot": ref_hot,
        "hot_sha256": hot_sha,
        "expect_emax": True,
        "test_mutants": True,
    })

    # 5: Active URSELL flip (long swell Tp=14s over 18m -> 0.25m + TRIAD LTA: deep URSELL<10 hoisted, shallow URSELL>=10 skipped!)
    dst = os.path.join(work_dir, "xnl_ursell_flip")
    urs_depths = [18.0, 14.0, 8.0, 3.0, 1.0, 0.45, 0.25]
    write_case_files(
        dst,
        {
            "urs.bot": fmt_grid(7, 5, lambda ix, iy: urs_depths[ix]),
            "urs.wnd": fmt_wind(7, 5, 2.0, 0.0),
        },
        """PROJ 'xnlurs' 'H2'
CGRID 0. 0. 0. 600. 400. 6 4 CIRCLE 24 0.05 0.50 14
INPGRID BOTTOM 0. 0. 0. 6 4 100. 100.
READINP BOTTOM 1. 'urs.bot' 3 0 FREE
INPGRID WIND 0. 0. 0. 6 4 100. 100.
READINP WIND 1. 'urs.wnd' 3 0 FREE
BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES
BOUNDSPEC SIDE W CCW CONSTANT PAR 2.0 14.0 0. 20.
GEN3 KOMEN 2.36E-5 3.02E-3 DRAG WU
QUAD 53
TRIAD LTA
BREAKING CONSTANT 1.0 0.73
NUM STOPC 0.005 0.01 0.005 99.5 STAT 3
COMPUTE
HOTFILE 'swg_final.hot' UNFORMATTED
STOP
""",
    )
    caps, ref_hot, hot_sha = dump_and_oracle(dst, swangpu, oracle, 1, "xnl_ursell_flip")
    manifest["s2_cases"].append({
        "name": "xnl_ursell_flip",
        "caps": caps,
        "hot": ref_hot,
        "hot_sha256": hot_sha,
        "expect_ursell_skip": True,
    })

    # 6: MODE STAT ONED (F_3 & F_4 empty!)
    dst = os.path.join(work_dir, "xnl_oned")
    write_case_files(
        dst,
        {
            "oned.bot": " ".join(f"{25.0 - 2.0 * ix:.4f}" for ix in range(7)) + "\n",
        },
        """PROJ 'xnl1d' 'H3'
MODE STAT ONED
CGRID REG 0. 0. 0. 6000. 0. 6 0 CIRCLE 24 0.06 0.60 14
INPGRID BOTTOM REG 0. 0. 0. 6 0 1000. 1.
READINP BOTTOM 1. 'oned.bot' 3 0 FREE
WIND 10.0 0.0
BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES
BOUNDSPEC SIDE W CCW CONSTANT PAR 1.5 7.5 0. 25.
GEN3 KOMEN 2.36E-5 3.02E-3 DRAG WU
QUAD 51
BREAKING CONSTANT 1.0 0.73
NUM STOPC 0.005 0.01 0.005 99.5 STAT 3
COMPUTE
HOTFILE 'swg_final.hot' UNFORMATTED
STOP
""",
    )
    caps, ref_hot, hot_sha = dump_and_oracle(dst, swangpu, oracle, 1, "xnl_oned")
    manifest["s2_cases"].append({
        "name": "xnl_oned",
        "caps": caps,
        "hot": ref_hot,
        "hot_sha256": hot_sha,
    })

    # 7: NSTATC=1 (3 time steps)
    dst = os.path.join(work_dir, "xnl_nstat_3step")
    write_case_files(
        dst,
        {
            "ns.bot": fmt_grid(7, 5, lambda ix, iy: 20.0 - 1.5 * ix),
            "ns.wnd": fmt_wind(7, 5, 11.0, 2.0),
        },
        """PROJ 'xnlns3' 'H4'
MODE NONSTAT TWOD
CGRID 0. 0. 0. 6000. 4000. 6 4 CIRCLE 24 0.06 0.60 14
INPGRID BOTTOM 0. 0. 0. 6 4 1000. 1000.
READINP BOTTOM 1. 'ns.bot' 3 0 FREE
INPGRID WIND 0. 0. 0. 6 4 1000. 1000.
READINP WIND 1. 'ns.wnd' 3 0 FREE
BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES
BOUNDSPEC SIDE W CCW CONSTANT PAR 1.5 7.5 10. 25.
GEN3 KOMEN 2.36E-5 3.02E-3 DRAG WU
QUAD 53
BREAKING CONSTANT 1.0 0.73
INITIAL ZERO
NUM STOPC 0.005 0.01 0.005 99.5 NONSTAT 2
COMPUTE NONSTAT 20000101.000000 5 MIN 20000101.001500
HOTFILE 'swg_final.hot' UNFORMATTED
STOP
""",
    )
    caps, ref_hot, hot_sha = dump_and_oracle(dst, swangpu, oracle, 3, "xnl_nstat_3step")
    manifest["s2_cases"].append({
        "name": "xnl_nstat_3step",
        "caps": caps,
        "hot": ref_hot,
        "hot_sha256": hot_sha,
    })

    # 8: ICOND=4 warm-start (generate seed hotfile first, then run INIT HOTSTART SINGLE)
    seed_dir = os.path.join(work_dir, "_icond4_seed")
    write_case_files(
        seed_dir,
        {
            "ic4.bot": fmt_grid(7, 5, lambda ix, iy: 22.0 - 1.5 * ix),
        },
        """PROJ 'xnlseed' 'H5'
CGRID 0. 0. 0. 6000. 4000. 6 4 CIRCLE 24 0.06 0.60 14
INPGRID BOTTOM 0. 0. 0. 6 4 1000. 1000.
READINP BOTTOM 1. 'ic4.bot' 3 0 FREE
BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES
BOUNDSPEC SIDE W CCW CONSTANT PAR 1.6 7.5 10. 25.
FRICTION JONSWAP
BREAKING CONSTANT 1.0 0.73
OFF QUAD
NUM STOPC 0.005 0.01 0.005 99.5 STAT 2
COMPUTE
HOTFILE 'init.hot' UNFORMATTED
STOP
""",
    )
    rc, out, err = run_cmd([oracle], cwd=seed_dir, timeout_s=120)
    if rc != 0 or not os.path.exists(os.path.join(seed_dir, "init.hot")):
        raise RuntimeError(f"seed hotfile failed: {out[-300:]}\n{err[-300:]}")
    seed_hot = os.path.join(seed_dir, "init.hot")

    dst = os.path.join(work_dir, "xnl_icond4")
    write_case_files(
        dst,
        {
            "ic4.bot": fmt_grid(7, 5, lambda ix, iy: 22.0 - 1.5 * ix),
        },
        """PROJ 'xnlic4' 'H5'
CGRID 0. 0. 0. 6000. 4000. 6 4 CIRCLE 24 0.06 0.60 14
INPGRID BOTTOM 0. 0. 0. 6 4 1000. 1000.
READINP BOTTOM 1. 'ic4.bot' 3 0 FREE
WIND 8.0 10.0
BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES
BOUNDSPEC SIDE W CCW CONSTANT PAR 1.6 7.5 10. 25.
INIT HOTSTART SINGLE 'init.hot' UNFORMATTED
GEN3 WESTHUYSEN DRAG WU
FRICTION JONSWAP
BREAKING CONSTANT 1.0 0.73
QUAD 53
NUM STOPC 0.005 0.01 0.005 99.5 STAT 3
COMPUTE
HOTFILE 'swg_final.hot' UNFORMATTED
STOP
""",
    )
    shutil.copy2(seed_hot, os.path.join(dst, "init.hot"))
    caps, ref_hot, hot_sha = dump_and_oracle(dst, swangpu, oracle, 1, "xnl_icond4")
    manifest["s2_cases"].append({
        "name": "xnl_icond4",
        "caps": caps,
        "hot": ref_hot,
        "hot_sha256": hot_sha,
    })
    # Same deck is also directly M1-POS admissible (ICOND=4, no wind/ADDDIS, IQUAD=53) -> test B=8 & G=B!
    # Astra A5: generate REAL pristine bbd80445 oracle hotfiles & capsules for EVERY active slot (0..6)!
    ic4_batch_caps = [caps[0]]
    ic4_batch_hots = [ref_hot]
    ic4_batch_shas = [hot_sha]
    for slot_c in range(1, 7):
        dmul = 1.0 + 0.02 * float(slot_c)
        hs_c = 1.6 + 0.1 * float(slot_c)
        s_seed = os.path.join(work_dir, f"_icond4_seed_s{slot_c}")
        write_case_files(
            s_seed,
            {"ic4.bot": fmt_grid(7, 5, lambda ix, iy, dm=dmul: (22.0 - 1.5 * ix) * dm)},
            f"""PROJ 'xnlse{slot_c}' 'H5'
CGRID 0. 0. 0. 6000. 4000. 6 4 CIRCLE 24 0.06 0.60 14
INPGRID BOTTOM 0. 0. 0. 6 4 1000. 1000.
READINP BOTTOM 1. 'ic4.bot' 3 0 FREE
BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES
BOUNDSPEC SIDE W CCW CONSTANT PAR {hs_c:.2f} 7.5 10. 25.
FRICTION JONSWAP
BREAKING CONSTANT 1.0 0.73
OFF QUAD
NUM STOPC 0.005 0.01 0.005 99.5 STAT 2
COMPUTE
HOTFILE 'init.hot' UNFORMATTED
STOP
""",
        )
        rc_s, out_s, err_s = run_cmd([oracle], cwd=s_seed, timeout_s=120)
        if rc_s != 0 or not os.path.exists(os.path.join(s_seed, "init.hot")):
            raise RuntimeError(f"seed hotfile slot {slot_c} failed: {out_s[-300:]}\n{err_s[-300:]}")
        s_dst = os.path.join(work_dir, f"xnl_m1pos_icond4_slot{slot_c}")
        write_case_files(
            s_dst,
            {"ic4.bot": fmt_grid(7, 5, lambda ix, iy, dm=dmul: (22.0 - 1.5 * ix) * dm)},
            f"""PROJ 'xnli{slot_c}' 'H5'
CGRID 0. 0. 0. 6000. 4000. 6 4 CIRCLE 24 0.06 0.60 14
INPGRID BOTTOM 0. 0. 0. 6 4 1000. 1000.
READINP BOTTOM 1. 'ic4.bot' 3 0 FREE
WIND 8.0 10.0
BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES
BOUNDSPEC SIDE W CCW CONSTANT PAR {hs_c:.2f} 7.5 10. 25.
INIT HOTSTART SINGLE 'init.hot' UNFORMATTED
GEN3 WESTHUYSEN DRAG WU
FRICTION JONSWAP
BREAKING CONSTANT 1.0 0.73
QUAD 53
NUM STOPC 0.005 0.01 0.005 99.5 STAT 3
COMPUTE
HOTFILE 'swg_final.hot' UNFORMATTED
STOP
""",
        )
        shutil.copy2(os.path.join(s_seed, "init.hot"), os.path.join(s_dst, "init.hot"))
        shutil.rmtree(s_seed, ignore_errors=True)
        scaps, shot, ssha = dump_and_oracle(s_dst, swangpu, oracle, 1, f"xnl_m1pos_icond4_slot{slot_c}")
        ic4_batch_caps.append(scaps[0])
        ic4_batch_hots.append(shot)
        ic4_batch_shas.append(ssha)

    manifest["m1pos_cases"].append({
        "name": "xnl_m1pos_icond4",
        "caps": caps,
        "hot": ref_hot,
        "hot_sha256": hot_sha,
        "batch": 8,
        "g_eq_b": True,
        "batch_caps": ic4_batch_caps,
        "batch_hots": ic4_batch_hots,
        "batch_hot_sha256s": ic4_batch_shas,
        "test_mutants": True,
        "test_vram_refusal": True,
    })

    # 9: LPREDT cold-start without PRECOR (IWIND=0, NSTATC=0, ICOND=0 -> iter 1 in-level, iter 2+ hoisted in S2)
    dst = os.path.join(work_dir, "xnl_lpredt_cold")
    write_case_files(
        dst,
        {
            "lp.bot": fmt_grid(7, 5, lambda ix, iy: 25.0),
        },
        """PROJ 'xnllp' 'H6'
SET MAXERR 2
CGRID 0. 0. 0. 6000. 4000. 6 4 CIRCLE 24 0.06 0.60 14
INPGRID BOTTOM 0. 0. 0. 6 4 1000. 1000.
READINP BOTTOM 1. 'lp.bot' 3 0 FREE
BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES
BOUNDSPEC SIDE W CCW CONSTANT PAR 1.5 7.5 10. 25.
QUAD 51
BREAKING CONSTANT 1.0 0.73
NUM STOPC 0.005 0.01 0.005 99.5 STAT 3
COMPUTE
HOTFILE 'swg_final.hot' UNFORMATTED
STOP
""",
    )
    caps, ref_hot, hot_sha = dump_and_oracle(dst, swangpu, oracle, 1, "xnl_lpredt_cold")
    manifest["s2_cases"].append({
        "name": "xnl_lpredt_cold",
        "caps": caps,
        "hot": ref_hot,
        "hot_sha256": hot_sha,
        "expect_inlevel": True,
    })

    # 10: KREPTX != 0 (COORD CARTESIAN REPEATING -> stays 100% in-level in S2!)
    dst = os.path.join(work_dir, "xnl_kreptx")
    write_case_files(
        dst,
        {
            "kr.bot": fmt_grid(7, 5, lambda ix, iy: 20.0 - 1.0 * iy),
            "kr.wnd": fmt_wind(7, 5, 10.0, 4.0),
        },
        """PROJ 'xnlkr' 'H7'
COORD CARTESIAN REPEATING
CGRID REG 0. 0. 0. 6000. 4000. 6 4 CIRCLE 24 0.06 0.60 14
INPGRID BOTTOM REG 0. 0. 0. 6 4 1000. 1000.
READINP BOTTOM 1. 'kr.bot' 3 0 FREE
INPGRID WIND REG 0. 0. 0. 6 4 1000. 1000.
READINP WIND 1. 'kr.wnd' 3 0 FREE
BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES
BOUNDSPEC SIDE S CCW CONSTANT PAR 1.5 7.5 80. 25.
GEN3 KOMEN 2.36E-5 3.02E-3 DRAG WU
QUAD 51
BREAKING CONSTANT 1.0 0.73
NUM STOPC 0.005 0.01 0.005 99.5 STAT 3
COMPUTE
HOTFILE 'swg_final.hot' UNFORMATTED
STOP
""",
    )
    caps, ref_hot, hot_sha = dump_and_oracle(dst, swangpu, oracle, 1, "xnl_kreptx")
    manifest["s2_cases"].append({
        "name": "xnl_kreptx",
        "caps": caps,
        "hot": ref_hot,
        "hot_sha256": hot_sha,
        "expect_inlevel": True,
    })

    # 11-13: M1-POS GEN3 WESTHUYSEN + IQUAD=51/52/53 (PRECOR iter 1->2+ hoisted kSmemMemnl4!)
    # Astra A5: generate REAL pristine bbd80445 oracle hotfiles & capsules for EVERY active slot (0..batch_n-2)!
    for iq, batch_n, gb in [(51, 4, False), (52, 4, True), (53, 4, True)]:
        name = f"xnl_m1pos_wrt{iq}"
        dst = os.path.join(work_dir, name)
        write_case_files(
            dst,
            {
                "m1.bot": fmt_grid(7, 5, lambda ix, iy: 25.0 - 1.5 * ix),
                "m1.wnd": fmt_wind(7, 5, 11.0, 2.0),
            },
            f"""PROJ 'm1wrt{iq}' 'M1'
CGRID 0. 0. 0. 6000. 4000. 6 4 CIRCLE 24 0.06 0.60 14
INPGRID BOTTOM 0. 0. 0. 6 4 1000. 1000.
READINP BOTTOM 1. 'm1.bot' 3 0 FREE
INPGRID WIND 0. 0. 0. 6 4 1000. 1000.
READINP WIND 1. 'm1.wnd' 3 0 FREE
BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES
BOUNDSPEC SIDE W CCW CONSTANT PAR 1.6 7.5 10. 25.
GEN3 WESTHUYSEN DRAG WU
QUAD {iq}
FRICTION JONSWAP
BREAKING CONSTANT 1.0 0.73
NUM STOPC 0.005 0.01 0.005 99.5 STAT 3
COMPUTE
HOTFILE 'swg_final.hot' UNFORMATTED
STOP
""",
        )
        caps, ref_hot, hot_sha = dump_and_oracle(dst, swangpu, oracle, 1, name)
        b_caps = [caps[0]]
        b_hots = [ref_hot]
        b_shas = [hot_sha]
        for slot_c in range(1, batch_n - 1):
            dmul = (1.0 + 0.02 * float(slot_c)) if gb else 1.0
            hs_c = 1.6 + 0.2 * float(slot_c)
            s_dst = os.path.join(work_dir, f"{name}_slot{slot_c}")
            write_case_files(
                s_dst,
                {
                    "m1.bot": fmt_grid(7, 5, lambda ix, iy, dm=dmul: (25.0 - 1.5 * ix) * dm),
                    "m1.wnd": fmt_wind(7, 5, 11.0, 2.0),
                },
                f"""PROJ 'm1w{iq}s{slot_c}' 'M1'
CGRID 0. 0. 0. 6000. 4000. 6 4 CIRCLE 24 0.06 0.60 14
INPGRID BOTTOM 0. 0. 0. 6 4 1000. 1000.
READINP BOTTOM 1. 'm1.bot' 3 0 FREE
INPGRID WIND 0. 0. 0. 6 4 1000. 1000.
READINP WIND 1. 'm1.wnd' 3 0 FREE
BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES
BOUNDSPEC SIDE W CCW CONSTANT PAR {hs_c:.2f} 7.5 10. 25.
GEN3 WESTHUYSEN DRAG WU
QUAD {iq}
FRICTION JONSWAP
BREAKING CONSTANT 1.0 0.73
NUM STOPC 0.005 0.01 0.005 99.5 STAT 3
COMPUTE
HOTFILE 'swg_final.hot' UNFORMATTED
STOP
""",
            )
            scaps, shot, ssha = dump_and_oracle(s_dst, swangpu, oracle, 1, f"{name}_slot{slot_c}")
            b_caps.append(scaps[0])
            b_hots.append(shot)
            b_shas.append(ssha)

        manifest["m1pos_cases"].append({
            "name": name,
            "caps": caps,
            "hot": ref_hot,
            "hot_sha256": hot_sha,
            "batch": batch_n,
            "g_eq_b": gb,
            "batch_caps": b_caps,
            "batch_hots": b_hots,
            "batch_hot_sha256s": b_shas,
            "test_mutants": (iq == 53),
            "test_vram_refusal": (iq == 51),
        })

    shutil.rmtree(seed_dir, ignore_errors=True)
    mpath = os.path.join(work_dir, "manifest.json")
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"[mk_hoist_fixtures] generated {len(manifest['s2_cases'])} S2 + {len(manifest['m1pos_cases'])} M1-POS oracle fixtures -> {mpath}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--swangpu", required=True)
    default_oracle = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "oracle", "build", "serial", "swan.exe",
    )
    ap.add_argument("--oracle", default=os.environ.get("SWG_ORACLE_REF", default_oracle))
    args = ap.parse_args()
    build_all(args.work_dir, args.swangpu, args.oracle)


if __name__ == "__main__":
    main()
