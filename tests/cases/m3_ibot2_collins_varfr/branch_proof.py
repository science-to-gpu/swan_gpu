#!/usr/bin/env python3
"""Serial-oracle branch proof of the four m3 VARFR decks (lane m3-varcf-b1): reads the binary MAT block output of the
pinned serial SWAN 41.51 run of each deck and of its constant-friction control (mkdecks.py --control) and checks

  * VARFR reached SBOT: the FRC output (COMPDA(:,JFRC2), swanout1.ftn:2767) holds the sand AND the reef value on wet
    points (Madsen: also 0 on wet points -> SBOT AKN = 0.001)
  * SBOT fired: DISBOT (Sfric, ADDDIS DSXB) > 0 on wet points
  * VARFR changed the answer: Hsig differs from the constant-friction control on wet points

Usage: branch_proof.py <runs_dir> <out.json>
   <runs_dir>/<case>-serial/<case>.mat and <runs_dir>/ctl/<case>_ctl/<case>.mat must exist.
Exit 0 only when every check of every deck passes.
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "tools"))
from swgcmp import loaders as L  # noqa: E402
import numpy as np  # noqa: E402

CASES = {"m3_ibot2_collins_varfr": ("COLL", (0.015, 0.06)), "m3_ibot3_madsen_varfr": ("MAD", (0.005, 0.1)),
         "m3_ibot2_sph_varfr": ("COLL", (0.015, 0.06)), "m3_ibot3_sph_varfr": ("MAD", (0.005, 0.1))}


def mat(path):
    d = L.load_mat5(path, "m")
    return {k[2:]: np.asarray(v.data(), dtype=np.float64) for k, v in d.items() if not k.endswith(".valid")}


def main(runs, out):
    res, ok_all = {}, True
    for case, (kind, (sand, reef)) in CASES.items():
        v = mat(os.path.join(runs, case + "-serial", case + ".mat"))
        c = mat(os.path.join(runs, "ctl", case + "_ctl", case + ".mat"))
        wet = v["Depth"] > 0.05
        frc = v["FrCoef"][wet].astype(np.float32)
        hs, hs_c = v["Hsig"][wet], c["Hsig"][wet]
        dif = np.abs(hs - hs_c)
        r = {
            "wet_points": int(wet.sum()),
            "frc_sand_wet": int((frc == np.float32(sand)).sum()),
            "frc_reef_wet": int((frc == np.float32(reef)).sum()),
            "frc_zero_wet": int((frc == 0).sum()),
            "disbot_pos_wet": int((v["Sfric"][wet] > 0).sum()),
            "disbot_max": float(v["Sfric"][wet].max()),
            "hs_diff_points": int((dif > 0).sum()),
            "hs_max_abs_diff_m": float(dif.max()),
            "hs_min_varfr_m": float(hs.min()), "hs_max_varfr_m": float(hs.max()),
            "ubot_max_m_s": float(v["Ubot"][wet].max()),
        }
        ok = (r["frc_sand_wet"] > 0 and r["frc_reef_wet"] > 0 and r["disbot_pos_wet"] > 0 and r["hs_diff_points"] > 0
              and (kind != "MAD" or r["frc_zero_wet"] > 0))
        r["pass"] = bool(ok)
        ok_all = ok_all and ok
        res[case] = r
    doc = {"pass": bool(ok_all), "cases": res,
           "note": "[M] pinned serial SWAN 41.51 runs (bbd80445...) of the VARFR decks vs constant-friction controls"}
    with open(out, "w") as f:
        json.dump(doc, f, indent=1)
        f.write("\n")
    print(json.dumps(doc, indent=1))
    return 0 if ok_all else 1


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1], sys.argv[2]))
