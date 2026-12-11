#!/usr/bin/env python3
"""Deterministic generator & pinned-serial (bbd80445) manifest builder for tests/s2/decks/.

Covers every remaining structured release-2-full option not already exercised by the 47 pinned
decks under tests/cases/:
  - GEN1 (IGEN=1, IWIND=1), GEN2 (IGEN=2, IWIND=2)
  - Nonstationary Janssen HJLIM (IWIND=4, NSTATC=1, REAL*8 DT=60 s, 2-step chain)
  - Spatial sea-ice CICE ADCICE + INPGRID/READINP AICE (IICE=2, VARAICE=1)
  - Sea-ice dissipation D15 (IICE=4), M18 (IICE=5), R21B (IICE=6)
  - Jacobsen vegetation (IVEG=2)
  - Spatial turbulent viscosity (ITURBV=1, VARTUR=1)
  - Bragg scattering IBRAG=1, IBRAG=2, IBRAG=3, IBRAG=4 (FILE bottom spectrum)
  - Repeating-X circular grid (KREPTX=1)
  - OFF REFRAC + OFF FSHI + OFF RESCALE with ambient current (IREFR=0, ITFRE=0, BRESCL=0)
  - FTIM triad (ITRIAD=3) + Saprykina biphase (IBIPH=2) + Thornton-Guza (ISURF=4) + JONSWAP VAR (IBOT=4)
  - Whitecapping LHIG (IWCAP=3) + Zijlema drag (IDRAG=2)
  - Whitecapping BJ (IWCAP=4) + De Wit biphase (IBIPH=3)
  - ST6 FAN drag (IDRAG=5) and ST6 ECMWF drag (IDRAG=6)
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from tests.lib.swg_evidence import atomic_dump_json, sha256_file  # noqa: E402

PINNED_ORACLE_SHA256 = "bbd80445984023a905c26d6f2c684ad087bd3afe2ff33cab4f0aeef397c7302f"
DECKS_DIR = os.path.join(REPO_ROOT, "tests", "s2", "decks")


def fmt_grid(nx, ny, fn):
    lines = []
    for iy in range(ny):
        lines.append(" ".join(f"{fn(ix, iy):.4f}" for ix in range(nx)))
    return "\n".join(lines) + "\n"


def write_file(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def build_decks():
    specs = []

    def slope_bot(nx, ny, d0, d1):
        return fmt_grid(nx, ny, lambda ix, iy: d0 + (d1 - d0) * (ix / max(1, nx - 1)))

    # 1. GEN1 (IGEN=1, IWIND=1)
    specs.append({
        "name": "s2_gen1_iwind1",
        "options": ["IGEN=1", "IWIND=1"],
        "aux": "",
        "needs_aux_dir": False,
        "chain_steps": 1,
        "files": {
            "s2_slope20.bot": slope_bot(17, 11, 20.0, 4.0),
        },
        "input": """PROJ 's2gen1' 'S2'
CGRID REG 0. 0. 0. 16000. 10000. 16 10 CIRCLE 24 0.05 0.8 24
INPGRID BOTTOM REG 0. 0. 0. 16 10 1000. 1000.
READINP BOTTOM 1. 's2_slope20.bot' 3 0 FREE
WIND 14. 10.
BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES
BOUNDSPEC SIDE W CCW CONSTANT PAR 1.0 7.0 10. 25.
GEN1
NUM STOPC 0.005 0.01 0.005 99.5 STAT 10
COMPUTE
HOTFILE 'swg_final.hot' UNFORMATTED
STOP
""",
    })

    # 2. GEN2 (IGEN=2, IWIND=2)
    specs.append({
        "name": "s2_gen2_iwind2",
        "options": ["IGEN=2", "IWIND=2"],
        "aux": "",
        "needs_aux_dir": False,
        "chain_steps": 1,
        "files": {
            "s2_slope20.bot": slope_bot(17, 11, 20.0, 4.0),
        },
        "input": """PROJ 's2gen2' 'S2'
CGRID REG 0. 0. 0. 16000. 10000. 16 10 CIRCLE 24 0.05 0.8 24
INPGRID BOTTOM REG 0. 0. 0. 16 10 1000. 1000.
READINP BOTTOM 1. 's2_slope20.bot' 3 0 FREE
WIND 14. 10.
BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES
BOUNDSPEC SIDE W CCW CONSTANT PAR 1.0 7.0 10. 25.
GEN2
NUM STOPC 0.005 0.01 0.005 99.5 STAT 10
COMPUTE
HOTFILE 'swg_final.hot' UNFORMATTED
STOP
""",
    })

    # 3. Nonstationary Janssen HJLIM (IWIND=4, NSTATC=1, REAL*8 DT=60s, active limiter, 2 steps)
    specs.append({
        "name": "s2_nstat_janssen_hjlim",
        "options": ["IWIND=4", "NSTATC=1", "HJLIM_REAL8_DT"],
        "aux": "",
        "needs_aux_dir": False,
        "chain_steps": 2,
        "files": {
            "s2_hjlim.bot": slope_bot(13, 9, 30.0, 12.0),
        },
        "input": """PROJ 's2hjlm' 'S2'
MODE NONSTAT TWOD
CGRID REG 0. 0. 0. 3600. 2400. 12 8 CIRCLE 24 0.05 0.875352187 25
INPGRID BOTTOM REG 0. 0. 0. 12 8 300. 300.
READINP BOTTOM 1. 's2_hjlim.bot' 3 0 FREE
WIND 25. 10.
BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES
BOUNDSPEC SIDE W CCW CONSTANT PAR 2.0 8.0 10. 25.
GEN3 JANSSEN
PROP BSBT
INITIAL ZERO
NUM STOPC 0.005 0.01 0.005 99.5 NONSTAT 4
COMPUTE NONSTAT 20000101.000000 60 SEC 20000101.000200
HOTFILE 'swg_final.hot' UNFORMATTED
STOP
""",
    })

    # 4. Spatial ice forcing CICE ADCICE + INPGRID/READINP AICE (IICE=2, VARAICE=1) — Finding A2 repro
    aice_grid = fmt_grid(17, 11, lambda ix, iy: 0.2 if ix < 8 else 0.7)
    specs.append({
        "name": "s2_cice_varaice",
        "options": ["IICE=2", "VARAICE=1"],
        "aux": "",
        "needs_aux_dir": False,
        "chain_steps": 1,
        "files": {
            "s2_slope20.bot": slope_bot(17, 11, 20.0, 4.0),
            "s2_cice.aice": aice_grid,
        },
        "input": """PROJ 's2cice' 'S2'
CGRID REG 0. 0. 0. 16000. 10000. 16 10 CIRCLE 24 0.05 0.8 24
INPGRID BOTTOM REG 0. 0. 0. 16 10 1000. 1000.
READINP BOTTOM 1. 's2_slope20.bot' 3 0 FREE
INPGRID AICE REG 0. 0. 0. 16 10 1000. 1000.
READINP AICE 1. 's2_cice.aice' 3 0 FREE
WIND 14. 15.
BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES
BOUNDSPEC SIDE W CCW CONSTANT PAR 1.2 8.0 15. 25.
GEN3 KOMEN
CICE ADCICE
NUM STOPC 0.005 0.01 0.005 99.5 STAT 10
COMPUTE
HOTFILE 'swg_final.hot' UNFORMATTED
STOP
""",
    })

    # 5-7. Sea-ice D15 (IICE=4), M18 (IICE=5), R21B (IICE=6)
    for cname, opt, sice_line in [
        ("s2_ice_d15", "IICE=4", "SICE D15 0.02"),
        ("s2_ice_m18", "IICE=5", "SICE M18 0.05"),
        ("s2_ice_r21b", "IICE=6", "SICE R21B 0.03 2.5"),
    ]:
        specs.append({
            "name": cname,
            "options": [opt],
            "aux": "",
            "needs_aux_dir": False,
            "chain_steps": 1,
            "files": {
                "s2_ice.bot": slope_bot(17, 11, 15.0, 6.0),
            },
            "input": f"""PROJ '{cname[:8]}' 'S2'
CGRID REG 0. 0. 0. 1600. 1000. 16 10 CIRCLE 24 0.05 0.8 24
INPGRID BOTTOM REG 0. 0. 0. 16 10 100. 100.
READINP BOTTOM 1. 's2_ice.bot' 3 0 FREE
BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES
BOUNDSPEC SIDE W CCW CONSTANT PAR 1.4 8.0 10. 25.
OFF WCAP
OFF QUAD
ICE 0.6 0.5
{sice_line}
NUM STOPC 0.005 0.01 0.005 99.5 STAT 8
COMPUTE
HOTFILE 'swg_final.hot' UNFORMATTED
STOP
""",
        })

    # 8. Jacobsen vegetation (IVEG=2)
    specs.append({
        "name": "s2_veg2",
        "options": ["IVEG=2"],
        "aux": "",
        "needs_aux_dir": False,
        "chain_steps": 1,
        "files": {
            "s2_veg2.bot": slope_bot(17, 11, 5.0, 2.0),
        },
        "input": """PROJ 's2veg2' 'S2'
CGRID REG 0. 0. 0. 800. 500. 16 10 CIRCLE 24 0.05 0.8 20
INPGRID BOTTOM REG 0. 0. 0. 16 10 50. 50.
READINP BOTTOM 1. 's2_veg2.bot' 3 0 FREE
BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES
BOUNDSPEC SIDE W CCW CONSTANT PAR 1.0 7.0 5. 20.
OFF WCAP
OFF QUAD
VEGETATION 2 1.2 0.03 80 1.0
NUM STOPC 0.005 0.01 0.005 99.5 STAT 8
COMPUTE
HOTFILE 'swg_final.hot' UNFORMATTED
STOP
""",
    })

    # 9. Spatial turbulence viscosity (ITURBV=1, VARTUR=1)
    turb_grid = fmt_grid(17, 11, lambda ix, iy: 0.005 + 0.010 * (ix / 16.0))
    specs.append({
        "name": "s2_turb",
        "options": ["ITURBV=1", "VARTUR=1"],
        "aux": "",
        "needs_aux_dir": False,
        "chain_steps": 1,
        "files": {
            "s2_turb.bot": slope_bot(17, 11, 8.0, 3.0),
            "s2_turb.trb": turb_grid,
        },
        "input": """PROJ 's2turb' 'S2'
CGRID REG 0. 0. 0. 800. 500. 16 10 CIRCLE 24 0.05 0.8 20
INPGRID BOTTOM REG 0. 0. 0. 16 10 50. 50.
READINP BOTTOM 1. 's2_turb.bot' 3 0 FREE
INPGRID TURB REG 0. 0. 0. 16 10 50. 50.
READINP TURB 1. 's2_turb.trb' 3 0 FREE
BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES
BOUNDSPEC SIDE W CCW CONSTANT PAR 1.2 8.0 5. 20.
OFF WCAP
OFF QUAD
TURB 0.01
NUM STOPC 0.005 0.01 0.005 99.5 STAT 8
COMPUTE
HOTFILE 'swg_final.hot' UNFORMATTED
STOP
""",
    })

    # 10-13. Bragg scattering IBRAG=1, 2, 3, 4 (FILE bottom spectrum)
    brag_spc = fmt_grid(4, 4, lambda ix, iy: 0.002 + 0.001 * ((ix + iy) % 3))
    for ib in (1, 2, 3, 4):
        cname = f"s2_brag{ib}"
        specs.append({
            "name": cname,
            "options": [f"IBRAG={ib}"],
            "aux": "",
            "needs_aux_dir": False,
            "chain_steps": 1,
            "files": {
                "s2_brag.bot": slope_bot(13, 9, 6.0, 3.0),
                "s2_brag.spc": brag_spc,
            },
            "input": f"""PROJ '{cname}' 'S2'
CGRID REG 0. 0. 0. 600. 400. 12 8 CIRCLE 24 0.05 0.5 16
INPGRID BOTTOM REG 0. 0. 0. 12 8 50. 50.
READINP BOTTOM 1. 's2_brag.bot' 3 0 FREE
BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES
BOUNDSPEC SIDE W CCW CONSTANT PAR 1.0 9.0 10. 20.
OFF WCAP
OFF QUAD
OFF BREA
BRAGG {ib} 1 2.0 FILE 's2_brag.spc' 3 3 3 0.05 0.05
NUM STOPC 0.005 0.01 0.005 99.5 STAT 6
COMPUTE
HOTFILE 'swg_final.hot' UNFORMATTED
STOP
""",
        })

    # 14. Repeating-X circular grid (KREPTX=1)
    specs.append({
        "name": "s2_kreptx",
        "options": ["KREPTX=1"],
        "aux": "",
        "needs_aux_dir": False,
        "chain_steps": 1,
        "files": {
            "s2_kreptx.bot": fmt_grid(13, 9, lambda ix, iy: 12.0 - 0.8 * iy),
        },
        "input": """PROJ 's2krpx' 'S2'
COORD CARTESIAN REPEATING
CGRID REG 0. 0. 0. 1200. 800. 12 8 CIRCLE 24 0.05 0.8 20
INPGRID BOTTOM REG 0. 0. 0. 12 8 100. 100.
READINP BOTTOM 1. 's2_kreptx.bot' 3 0 FREE
BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES
BOUNDSPEC SIDE S CCW CONSTANT PAR 1.4 8.0 75. 20.
OFF WCAP
OFF QUAD
BREAKING
FRICTION
NUM STOPC 0.005 0.01 0.005 99.5 STAT 8
COMPUTE
HOTFILE 'swg_final.hot' UNFORMATTED
STOP
""",
    })

    # 15. OFF REFRAC + OFF FSHI + OFF RESCALE with ambient current (IREFR=0, ITFRE=0, BRESCL=0)
    cur_grid = fmt_grid(15, 11, lambda ix, iy: 0.4) + fmt_grid(15, 11, lambda ix, iy: 0.2)
    specs.append({
        "name": "s2_flags_off",
        "options": ["IREFR=0", "ITFRE=0", "BRESCL=0"],
        "aux": "",
        "needs_aux_dir": False,
        "chain_steps": 1,
        "files": {
            "s2_flags.bot": slope_bot(15, 11, 14.0, 3.5),
            "s2_flags.cur": cur_grid,
        },
        "input": """PROJ 's2flgo' 'S2'
CGRID REG 0. 0. 0. 1400. 1000. 14 10 CIRCLE 24 0.05 0.8 20
INPGRID BOTTOM REG 0. 0. 0. 14 10 100. 100.
READINP BOTTOM 1. 's2_flags.bot' 3 0 FREE
INPGRID CURRENT REG 0. 0. 0. 14 10 100. 100.
READINP CURRENT 1. 's2_flags.cur' 3 0 FREE
BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES
BOUNDSPEC SIDE W CCW CONSTANT PAR 1.5 9.0 15. 20.
OFF WCAP
OFF QUAD
OFF REFRAC
OFF FSHI
OFF RESCALE
BREAKING
NUM STOPC 0.005 0.01 0.005 99.5 STAT 8
COMPUTE
HOTFILE 'swg_final.hot' UNFORMATTED
STOP
""",
    })

    # 16. FTIM triad (ITRIAD=3) + Saprykina biphase (IBIPH=2) + TG surf (ISURF=4) + JONSWAP VAR (IBOT=4)
    specs.append({
        "name": "s2_triad_ftim_biph2",
        "options": ["ITRIAD=3", "IBIPH=2", "ISURF=4", "IBOT=4"],
        "aux": "",
        "needs_aux_dir": False,
        "chain_steps": 1,
        "files": {
            "s2_ftim.bot": slope_bot(17, 11, 10.0, 1.5),
        },
        "input": """PROJ 's2ftim' 'S2'
CGRID REG 0. 0. 0. 800. 500. 16 10 CIRCLE 24 0.05 0.8 24
INPGRID BOTTOM REG 0. 0. 0. 16 10 50. 50.
READINP BOTTOM 1. 's2_ftim.bot' 3 0 FREE
BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES
BOUNDSPEC SIDE W CCW CONSTANT PAR 1.5 10.0 5. 20.
OFF WCAP
OFF QUAD
TRIAD FTIM 0.1 BIPHASE SAPR 1.0
BREAKING TG 1.0 0.42
FRICTION JON VAR 0.038 0.067
NUM STOPC 0.005 0.01 0.005 99.5 STAT 8
COMPUTE
HOTFILE 'swg_final.hot' UNFORMATTED
STOP
""",
    })

    # 17. IWCAP=3 (LHIG) + IDRAG=2 (FIT / Zijlema)
    specs.append({
        "name": "s2_wcap3_drag2",
        "options": ["IWCAP=3", "IDRAG=2"],
        "aux": "",
        "needs_aux_dir": False,
        "chain_steps": 1,
        "files": {
            "s2_slope20.bot": slope_bot(17, 11, 20.0, 4.0),
        },
        "input": """PROJ 's2wc3' 'S2'
CGRID REG 0. 0. 0. 16000. 10000. 16 10 CIRCLE 24 0.05 0.8 24
INPGRID BOTTOM REG 0. 0. 0. 16 10 1000. 1000.
READINP BOTTOM 1. 's2_slope20.bot' 3 0 FREE
WIND 15. 10.
BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES
BOUNDSPEC SIDE W CCW CONSTANT PAR 1.4 7.5 10. 25.
GEN3 KOMEN 2.36E-5 3.02E-3 DRAG FIT
WCAP LHIG 0.5
NUM STOPC 0.005 0.01 0.005 99.5 STAT 10
COMPUTE
HOTFILE 'swg_final.hot' UNFORMATTED
STOP
""",
    })

    # 18. IWCAP=4 (BJ) + IBIPH=3 (De Wit)
    specs.append({
        "name": "s2_wcap4_biph3",
        "options": ["IWCAP=4", "IBIPH=3"],
        "aux": "",
        "needs_aux_dir": False,
        "chain_steps": 1,
        "files": {
            "s2_wcap4.bot": slope_bot(17, 11, 10.0, 2.0),
        },
        "input": """PROJ 's2wc4' 'S2'
CGRID REG 0. 0. 0. 1200. 800. 16 10 CIRCLE 24 0.05 0.8 24
INPGRID BOTTOM REG 0. 0. 0. 16 10 75. 80.
READINP BOTTOM 1. 's2_wcap4.bot' 3 0 FREE
WIND 14. 10.
BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES
BOUNDSPEC SIDE W CCW CONSTANT PAR 1.5 9.0 5. 20.
GEN3 KOMEN
WCAP BJ 0.88 1.0
TRIAD LTA 0.1 2.5 BIPHASE DEWIT 1.0
NUM STOPC 0.005 0.01 0.005 99.5 STAT 10
COMPUTE
HOTFILE 'swg_final.hot' UNFORMATTED
STOP
""",
    })

    # 19-20. IDRAG=5 (FAN) and IDRAG=6 (ECMWF) under ST6
    for cname, opt, kw in [
        ("s2_drag5_fan", "IDRAG=5", "FAN"),
        ("s2_drag6_ecmwf", "IDRAG=6", "ECMWF"),
    ]:
        specs.append({
            "name": cname,
            "options": [opt],
            "aux": "",
            "needs_aux_dir": False,
            "chain_steps": 1,
            "files": {
                "s2_slope20.bot": slope_bot(17, 11, 20.0, 4.0),
            },
            "input": f"""PROJ '{cname[:8]}' 'S2'
CGRID REG 0. 0. 0. 16000. 10000. 16 10 CIRCLE 24 0.05 0.8 24
INPGRID BOTTOM REG 0. 0. 0. 16 10 1000. 1000.
READINP BOTTOM 1. 's2_slope20.bot' 3 0 FREE
WIND 15. 10.
BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES
BOUNDSPEC SIDE W CCW CONSTANT PAR 1.2 7.5 15. 25.
GEN3 ST6 2.8E-6 3.5E-5 4.0 4.0 UP {kw} VECTAU U10P 32.0 AGROW 0.0015
SSWELL ARDHUIN 1.2
NUM STOPC 0.005 0.01 0.005 99.5 STAT 10
COMPUTE
HOTFILE 'swg_final.hot' UNFORMATTED
STOP
""",
        })

    return specs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oracle", required=True)
    args = ap.parse_args()

    oracle_sha = sha256_file(args.oracle)
    if oracle_sha != PINNED_ORACLE_SHA256:
        raise RuntimeError(f"oracle sha mismatch: {oracle_sha} != {PINNED_ORACLE_SHA256}")

    specs = build_decks()
    manifest = {
        "oracle_exe_sha256": oracle_sha,
        "deck_count": len(specs),
        "decks": [],
    }
    tmp_root = tempfile.mkdtemp(prefix="s2_mkdecks_")
    try:
        for sp in specs:
            ddir = os.path.join(DECKS_DIR, sp["name"])
            if os.path.exists(ddir):
                shutil.rmtree(ddir)
            os.makedirs(ddir, exist_ok=True)
            write_file(os.path.join(ddir, "INPUT.swn"), sp["input"])
            inps = []
            for fname, ftxt in sorted(sp["files"].items()):
                fpath = os.path.join(ddir, fname)
                write_file(fpath, ftxt)
                inps.append({
                    "name": fname,
                    "src": f"tests/s2/decks/{sp['name']}/{fname}",
                    "sha256": sha256_file(fpath),
                })

            # Stage and run pinned serial SWAN 41.51 oracle to pin swg_final.hot SHA-256
            rdir = os.path.join(tmp_root, sp["name"])
            os.makedirs(rdir, exist_ok=True)
            shutil.copy2(os.path.join(ddir, "INPUT.swn"), os.path.join(rdir, "INPUT"))
            for inp in inps:
                shutil.copy2(os.path.join(REPO_ROOT, inp["src"]), os.path.join(rdir, inp["name"]))
            p = subprocess.run([args.oracle], cwd=rdir, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=120, check=False)
            hot = os.path.join(rdir, "swg_final.hot")
            norm = os.path.join(rdir, "norm_end")
            errf = os.path.join(rdir, "Errfile")
            etxt = open(errf, "r", encoding="utf-8", errors="replace").read() if os.path.exists(errf) else ""
            if p.returncode != 0 or not os.path.exists(norm) or not os.path.exists(hot) or "Error" in etxt or "Severe" in etxt:
                raise RuntimeError(f"oracle failed for {sp['name']} (rc={p.returncode}):\n{etxt}\n{p.stderr}")
            hot_sha = sha256_file(hot)
            deck_sha = sha256_file(os.path.join(ddir, "INPUT.swn"))
            manifest["decks"].append({
                "name": sp["name"],
                "options": sp["options"],
                "aux": sp["aux"],
                "needs_aux_dir": sp["needs_aux_dir"],
                "chain_steps": sp["chain_steps"],
                "deck": f"tests/s2/decks/{sp['name']}/INPUT.swn",
                "deck_sha256": deck_sha,
                "inputs": inps,
                "reference_hot_sha256": hot_sha,
            })
            print(f"PINNED {sp['name']:24s} opts={','.join(sp['options']):34s} hot={hot_sha[:12]}", flush=True)
            shutil.rmtree(rdir, ignore_errors=True)
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    atomic_dump_json(manifest, os.path.join(DECKS_DIR, "manifest.json"))
    print(f"Generated & pinned {len(specs)} decks in tests/s2/decks/manifest.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
