#!/usr/bin/env python3
"""Deterministic generator for the 4 M4 special-physics SWAN 41.51 fixture decks.

Generates INPUT.swn, analytic .bot bathymetries, and case.json manifests under:
  tests/cases/m4_spec_diffrac/
  tests/cases/m4_spec_obstacle/
  tests/cases/m4_spec_veg/
  tests/cases/m4_spec_ice_mud/

Run during Phase 1 (CODE-ONLY) to author the decks with verified input SHA-256s;
Phase 2 (09:39Z+) runs pinned serial SWAN 41.51 via tests/m4_special/run_special_phys.sh
to freeze reference output hashes in case.json.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CASES_DIR = ROOT / "tests" / "cases"
SELF_PATH = Path(__file__).resolve()

NX, NY = 30, 20  # 31 x 21 computational grid points (MCGRD = 652), compact ~1 s serial oracle
DX, DY = 50.0, 50.0
MXC, MYC = NX + 1, NY + 1
LX, LY = NX * DX, NY * DY


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def format_bot(rows: list[list[float]]) -> str:
    return "\n".join(" ".join(f"{v:.3f}" for v in row) for row in rows) + "\n"


def build_diffrac_bot() -> list[list[float]]:
    """Gentle shelf 12.0 -> 4.0 m with mild y-shoal; breakwater obstacle sits at x = 725 m, y in [0, 525]."""
    rows: list[list[float]] = []
    for iy in range(MYC):
        y = iy * DY
        row: list[float] = []
        for ix in range(MXC):
            x = ix * DX
            frac_x = x / LX
            shoal = 0.6 * math.exp(-((x - 1050.0) ** 2 / 70000.0 + (y - 300.0) ** 2 / 40000.0))
            dep = 12.0 - 8.0 * frac_x - shoal
            row.append(dep)
        rows.append(row)
    return rows


def build_obstacle_bot() -> list[list[float]]:
    """Uniformly wet sloping shelf 10.0 -> 4.0 m across all 3 obstacle lines (const, Goda, d'Angremond)."""
    rows: list[list[float]] = []
    for iy in range(MYC):
        y = iy * DY
        row: list[float] = []
        for ix in range(MXC):
            x = ix * DX
            dep = 10.0 - 6.0 * (x / LX) + 0.3 * math.sin(math.pi * y / LY)
            row.append(dep)
        rows.append(row)
    return rows


def build_veg_bot() -> list[list[float]]:
    """Sloping shelf from 45.0 m offshore down to 0.6 m nearshore (with dry beach < 0 at eastern edge).

    With 2-layer VEGETATION 1 (LAYH = 1.5 m, 1.5 m -> SLAYH = 3.0 m) and Tp = 4.0 s:
      - dep > 35 m          -> KD = KMESPC * DEP > 10 early exit
      - 3.0 < dep <= 35 m   -> Regime 1: fully submerged 2-layer canopy
      - 1.5 <= dep <= 3.0 m -> Regime 3: partially submerged top layer
      - 0.05 < dep < 1.5 m  -> Regime 2: emergent bottom layer
    """
    rows: list[list[float]] = []
    for iy in range(MYC):
        y = iy * DY
        row: list[float] = []
        for ix in range(MXC):
            x = ix * DX
            t = x / LX
            # Smooth two-slope profile: rapid offshore drop + gentle nearshore terrace so all 3 regimes have many cells
            if t <= 0.4:
                dep = 50.0 - 107.5 * t  # 50.0 -> 7.0 m (KD > 10 offshore!)
            else:
                dep = 7.0 - 11.5 * (t - 0.4)  # 7.0 -> 0.10 m
            dep += 0.15 * math.cos(2.0 * math.pi * y / LY)
            row.append(dep)
        rows.append(row)
    return rows


def build_ice_mud_bot() -> list[list[float]]:
    """2D sloping shelf 14.0 -> 1.2 m with transverse bathymetric undulation driving 2D setup forces."""
    rows: list[list[float]] = []
    for iy in range(MYC):
        y = iy * DY
        row: list[float] = []
        for ix in range(MXC):
            x = ix * DX
            t = x / LX
            bar = 0.8 * math.exp(-((x - 1050.0) ** 2 / 40000.0 + (y - 500.0) ** 2 / 60000.0))
            dep = 14.0 - 12.6 * t - bar + 0.4 * math.sin(math.pi * y / LY)
            row.append(dep)
        rows.append(row)
    return rows


CASES = [
    {
        "name": "m4_spec_diffrac",
        "title": "Phase-decoupled refraction-diffraction (IDIFFR=1, Holthuijsen 2003): semi-infinite breakwater obstacle creating strong shadow-zone curvature, 5 smoothing passes (SMPAR=0.2, SMNUM=5, CGMOD=1), DIFPAR output",
        "bot_fn": build_diffrac_bot,
        "branches": [
            "DIFPAR total energy, mean k, mean Cg with high-freq tail (swancom5.ftn:5641-5681)",
            "DIFPAR 5 smoothing passes with CROSS obstacle guard (swancom5.ftn:5685-5768)",
            "DIFPAR X/Y Laplacian & DIFPARAM = SQRT(1+delta) (swancom5.ftn:5780-5894)",
            "DIFPAR central DIFPARDX/DIFPARDY + OPTG=1 rotation (swancom5.ftn:5899-5976)",
            "SPROXY CAX/CAY scaling (CGMOD=1) & SPROSD CAD update (swancom5.ftn:1079,1607)",
        ],
        "deck": (
            "PROJ 'm4_diffrac' 'M4'\n"
            "$ lane m4-special-phys-pack synthetic deck m4_spec_diffrac (tests/m4_special/mkcases.py)\n"
            "$\n"
            "CGRID 0. 0. 0. 1500. 1000. 30 20 CIRCLE 36 0.05 1.0 31\n"
            "INPGRID BOTTOM 0. 0. 0. 30 20 50. 50.\n"
            "READINP BOTTOM 1. 'm4_spec_diffrac.bot' 3 0 FREE\n"
            "BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES\n"
            "BOUNDSPEC SIDE W CCW CONSTANT PAR 1.5 8.0 0. 15.\n"
            "OFF QUAD\n"
            "OFF WCAP\n"
            "OFF BREA\n"
            "OBSTACLE TRANS 0.0 LINE 725. -10. 725. 525.\n"
            "DIFFRAC 1 0.2 5 1\n"
            "NUM STOPC 0.005 0.01 0.005 99.5 STAT 15\n"
            "POINTS 'P' 400 250 850 250 850 550 1100 250 1100 550 1300 350\n"
            "BLOCK 'COMPGRID' NOHEAD 'm4_spec_diffrac.mat' LAYOUT 3 XP YP DEP HS TM01 DIR DIFPAR\n"
            "TABLE 'P' HEAD 'm4_spec_diffrac.tab' XP YP DEP HS TM01 DIR DIFPAR\n"
            "SPEC 'P' SPEC2D 'm4_spec_diffrac.spc'\n"
            "COMPUTE\n"
            "HOTFILE 'swg_final.hot' UNFORMATTED\n"
            "STOP\n"
        ),
    },
    {
        "name": "m4_spec_obstacle",
        "title": "Sub-grid obstacles (NUMOBS=3): constant TRANS + specular RSPEC reflection, Goda & Seelig DAM + diffuse RDIFF reflection, and d'Angremond DAM DANG transmission on a 2D sloping shelf",
        "bot_fn": build_obstacle_bot,
        "branches": [
            "SWOBST / TCROSS CROSS(1:2, MCGRD) population (swanser.ftn:2485-2759)",
            "SWTRCF ITRAS=0 constant transmission Kt^2 (swanser.ftn:3109-3114)",
            "SWTRCF ITRAS=1 Goda & Seelig dam transmission (swanser.ftn:3115-3142)",
            "SWTRCF ITRAS=2 d'Angremond & Van der Meer dam transmission (swanser.ftn:3143-3214)",
            "REFLECT specular (LREFDIFF=0) & diffuse (LREFDIFF=1, POWN=2) REFLSO (swanser.ftn:3655-3788)",
            "STRSXY OBREDF upstream attenuation & SOURCE IMATRA += REFLSO",
        ],
        "deck": (
            "PROJ 'm4_obst' 'M4'\n"
            "$ lane m4-special-phys-pack synthetic deck m4_spec_obstacle (tests/m4_special/mkcases.py)\n"
            "$\n"
            "CGRID 0. 0. 0. 1500. 1000. 30 20 CIRCLE 36 0.05 1.0 31\n"
            "INPGRID BOTTOM 0. 0. 0. 30 20 50. 50.\n"
            "READINP BOTTOM 1. 'm4_spec_obstacle.bot' 3 0 FREE\n"
            "BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES\n"
            "BOUNDSPEC SIDE W CCW CONSTANT PAR 1.6 9.0 5. 20.\n"
            "OFF QUAD\n"
            "OFF WCAP\n"
            "OFF BREA\n"
            "OBSTACLE TRANS 0.5 REFL 0.4 RSPEC LINE 425. 50. 425. 475.\n"
            "OBSTACLE DAM GODA 0.8 2.6 0.15 REFL 0.3 RDIFF 2. LINE 725. 525. 725. 950.\n"
            "OBSTACLE DAM DANG 0.5 18.0 2.0 LINE 1025. 225. 1025. 775.\n"
            "NUM STOPC 0.005 0.01 0.005 99.5 STAT 15\n"
            "POINTS 'P' 350 250 500 250 650 750 800 750 950 500 1150 500\n"
            "BLOCK 'COMPGRID' NOHEAD 'm4_spec_obstacle.mat' LAYOUT 3 XP YP DEP HS TM01 RTP DIR DSPR\n"
            "TABLE 'P' HEAD 'm4_spec_obstacle.tab' XP YP DEP HS TM01 RTP DIR DSPR\n"
            "SPEC 'P' SPEC2D 'm4_spec_obstacle.spc'\n"
            "COMPUTE\n"
            "HOTFILE 'swg_final.hot' UNFORMATTED\n"
            "STOP\n"
        ),
    },
    {
        "name": "m4_spec_veg",
        "title": "Vegetation dissipation (IVEG=1, Suzuki et al. 2011 / Mendez & Losada 2004): 2-layer vertical canopy over 45 m -> 0.1 m profile exercising KD > 10 exit, submerged, partial-top-layer, and emergent regimes; DISV output",
        "bot_fn": build_veg_bot,
        "branches": [
            "SVEG IVEG=1 KD > 10 deep-water early exit (swancom2.ftn:857-858)",
            "SVEG IVEG=1 Regime 1 fully submerged multi-layer DEP > SLAYH (swancom2.ftn:870-882)",
            "SVEG IVEG=1 Regime 3 partial top layer LAYH(1) <= DEP <= SLAYH (swancom2.ftn:891-925)",
            "SVEG IVEG=1 Regime 2 emergent bottom layer DEP < LAYH(1) (swancom2.ftn:884-889)",
            "SVEG IMATDA += SVEGET & DISSC1(:,:,5) += SVEGET (DISV output)",
        ],
        "deck": (
            "PROJ 'm4_veg' 'M4'\n"
            "$ lane m4-special-phys-pack synthetic deck m4_spec_veg (tests/m4_special/mkcases.py)\n"
            "$\n"
            "CGRID 0. 0. 0. 1500. 1000. 30 20 CIRCLE 36 0.05 1.0 31\n"
            "INPGRID BOTTOM 0. 0. 0. 30 20 50. 50.\n"
            "READINP BOTTOM 1. 'm4_spec_veg.bot' 3 0 FREE\n"
            "BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES\n"
            "BOUNDSPEC SIDE W CCW CONSTANT PAR 1.2 4.0 0. 20.\n"
            "OFF QUAD\n"
            "OFF WCAP\n"
            "OFF BREA\n"
            "VEGETATION 1 1.5 0.04 100 1.0 1.5 0.02 50 0.8\n"
            "NUM STOPC 0.005 0.01 0.005 99.5 STAT 10\n"
            "POINTS 'P' 100 500 500 500 900 500 1150 500 1300 500 1400 500\n"
            "BLOCK 'COMPGRID' NOHEAD 'm4_spec_veg.mat' LAYOUT 3 XP YP DEP HS TM01 RTP DIR DISV\n"
            "TABLE 'P' HEAD 'm4_spec_veg.tab' XP YP DEP HS TM01 RTP DIR DISV\n"
            "SPEC 'P' SPEC2D 'm4_spec_veg.spc'\n"
            "COMPUTE\n"
            "HOTFILE 'swg_final.hot' UNFORMATTED\n"
            "STOP\n"
        ),
    },
    {
        "name": "m4_spec_ice_mud",
        "title": "Fluid mud (IMUD=1, Ng 2000) + Sea ice (IICE=3, SICE R19) + 2D Wave-induced setup (LSETUP=1) + surf breaking over a 2D undulating shelf; DISM, DISI, SETUP, FOR outputs",
        "bot_fn": build_ice_mud_bot,
        "branches": [
            "KSCIP2 / NG muddy wavenumber & dissipation DMW (K*D < 10 and bypass >= 10) (swanser.ftn:859-1027)",
            "SMUD IMATDA += 2*DMW*CGMUD & DISSC1(:,:,7) (DISM output) (swancom2.ftn:1325-1348)",
            "SICE IICE=3 R19 polynomial KI & DISSC1(:,:,8) (DISI output) (swancom2.ftn:1519-1580)",
            "SETUPP radiation stress RSXX/RSXY/RSYY, 2D forces WFRCX/WFRCY, SETUP2D & ref shift (swancom1.ftn:10217-10855)",
        ],
        "deck": (
            "PROJ 'm4_icemud' 'M4'\n"
            "$ lane m4-special-phys-pack synthetic deck m4_spec_ice_mud (tests/m4_special/mkcases.py)\n"
            "$\n"
            "CGRID 0. 0. 0. 1500. 1000. 30 20 CIRCLE 36 0.05 1.0 31\n"
            "INPGRID BOTTOM 0. 0. 0. 30 20 50. 50.\n"
            "READINP BOTTOM 1. 'm4_spec_ice_mud.bot' 3 0 FREE\n"
            "BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES\n"
            "BOUNDSPEC SIDE W CCW CONSTANT PAR 1.8 10.0 0. 20.\n"
            "OFF QUAD\n"
            "OFF WCAP\n"
            "BREAKING CONSTANT 1.0 0.73\n"
            "MUD 0.5 1300. 0.0076 1025. 1.3E-6\n"
            "ICE 0.6 0.5\n"
            "SICE R19 0. 0. 1.06E-3 0. 2.30E-2 0. 0.\n"
            "SETUP 0.0\n"
            "NUM STOPC 0.005 0.01 0.005 99.5 STAT 15\n"
            "POINTS 'P' 200 500 600 500 950 500 1050 500 1250 500 1400 750\n"
            "BLOCK 'COMPGRID' NOHEAD 'm4_spec_ice_mud.mat' LAYOUT 3 XP YP DEP HS TM01 DIR SETUP FOR DISM DISI AICE HICE\n"
            "TABLE 'P' HEAD 'm4_spec_ice_mud.tab' XP YP DEP HS TM01 DIR SETUP FOR DISM DISI\n"
            "SPEC 'P' SPEC2D 'm4_spec_ice_mud.spc'\n"
            "COMPUTE\n"
            "HOTFILE 'swg_final.hot' UNFORMATTED\n"
            "STOP\n"
        ),
    },
]


def main() -> None:
    self_sha = sha256_bytes(SELF_PATH.read_bytes())
    for spec in CASES:
        name = spec["name"]
        cdir = CASES_DIR / name
        cdir.mkdir(parents=True, exist_ok=True)

        bot_name = f"{name}.bot"
        bot_text = format_bot(spec["bot_fn"]())
        bot_bytes = bot_text.encode("ascii")
        (cdir / bot_name).write_bytes(bot_bytes)

        deck_bytes = spec["deck"].encode("ascii")
        (cdir / "INPUT.swn").write_bytes(deck_bytes)

        manifest = {
            "case": name,
            "title": spec["title"],
            "kind": "structured",
            "source": f"lane m4-special-phys-pack synthetic deck (tests/m4_special/mkcases.py): analytic bathymetry/forcing",
            "deck": "INPUT.swn",
            "deck_sha256": sha256_bytes(deck_bytes),
            "deck_origin": {
                "path": "tests/m4_special/mkcases.py",
                "sha256": self_sha,
                "changes": [
                    "generated; HOTFILE 'swg_final.hot' UNFORMATTED after COMPUTE (bit-preserving output)"
                ],
            },
            "inputs": [
                {
                    "name": bot_name,
                    "src": f"tests/cases/{name}/{bot_name}",
                    "sha256": sha256_bytes(bot_bytes),
                }
            ],
            "bit_preserving_outputs": [
                "swg_final.hot",
                f"{name}.mat",
            ],
            "volatile_outputs": [
                "PRINT",
                "swaninit",
                "norm_end",
                "Errfile",
            ],
            "timeout_s": 300,
            "m4_special": {
                "branches_targeted": spec["branches"],
            },
            "grid": {
                "mxc": MXC,
                "myc": MYC,
                "mcgrd": MXC * MYC + 1,
                "msc": 32,
                "mdc": 36,
                "type": "structured",
            },
            "reference": {
                "status": "PENDING_PHASE2_ORACLE_0939Z",
                "variant": "serial",
                "expected_exe_sha256": "bbd80445984023a905c26d6f2c684ad087bd3afe2ff33cab4f0aeef397c7302f",
            },
        }
        (cdir / "case.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
        print(f"generated {name}: deck_sha256={manifest['deck_sha256'][:12]} bot_sha256={manifest['inputs'][0]['sha256'][:12]}")


if __name__ == "__main__":
    main()
