#!/usr/bin/env python3
"""Pure-stdlib unit & integration test suite for scripts/compare_27basins_1h.py (lane m2-compare-27basins).

Runs with ZERO SWAN binaries and ZERO GPU usage under BOTH Python 3.12 (Conda) and system Python 3.15
with `-I -B -W error` (zero DeprecationWarning, zero ResourceWarning).
"""
import copy
import datetime
import fcntl
import io
import math
import os
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
import unittest
from unittest import mock
import zlib

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "tests", "lib"))

import compare_27basins_1h as cmp27  # noqa: E402
import swg_evidence as ev  # noqa: E402


def _tol():
    return cmp27.deep_merge_tolerances(cmp27.DEFAULT_TOLERANCES, None)


class TestMat5AndEvaluator(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.mkdtemp(prefix="swg_t_cmp27_")
        self.ref = os.path.join(self.td, "ref.mat")
        cmp27.write_mat5(
            self.ref,
            cmp27._make_sample_fields(),
            header_text="MATLAB 5.0 MAT-file, Created: 2026-12-08 00:00:01",
        )

    def tearDown(self):
        shutil.rmtree(self.td, ignore_errors=True)

    def test_a_header_diff_bitgleich(self):
        p = os.path.join(self.td, "gpu_hdr.mat")
        cmp27.write_mat5(
            p,
            cmp27._make_sample_fields(),
            header_text="MATLAB 5.0 MAT-file, Created: 2026-12-09 05:32:00",
        )
        with open(self.ref, "rb") as f1, open(p, "rb") as f2:
            self.assertNotEqual(f1.read(128), f2.read(128))
        r = cmp27.evaluate_mat_pair(
            p, self.ref, cmp27._clean_diag(True), cmp27._clean_diag(False), _tol(),
            required_fields=cmp27.ALL_KNOWN_FIELDS,
        )
        self.assertEqual(r["verdict"], "PASS (bitgleich)")
        self.assertEqual(r["total_bit_diffs"], 0)

    def test_b_1ulp_tamper_caught(self):
        one_ulp = cmp27.nextafter_f32(1.5 + 0.0005 * 200, 1)
        p = os.path.join(self.td, "gpu_1ulp.mat")
        cmp27.write_mat5(p, cmp27._make_sample_fields(hs_override={200: one_ulp}))
        r = cmp27.evaluate_mat_pair(
            p, self.ref, cmp27._clean_diag(True), cmp27._clean_diag(False), _tol(),
            required_fields=cmp27.ALL_KNOWN_FIELDS,
        )
        self.assertEqual(r["verdict"], "PASS (in Toleranz)")
        self.assertEqual(r["total_bit_diffs"], 1)
        self.assertEqual(r["fields"]["Hsig"]["bit_diffs"], 1)

    def test_compressed_mat5_and_nonstat_suffixes(self):
        plain = os.path.join(self.td, "nonstat_plain.mat")
        fields = [
            ("Depth", 2, 2, [5.0, 6.0, -999.0, 7.0]),
            ("Hsig_20261209_060000", 2, 2, [1.2, 1.3, float("nan"), 1.4]),
            ("RTpeak_20261209_060000", 2, 2, [8.0, 8.1, float("nan"), 8.2]),
            ("Tm01_20261209_060000", 2, 2, [6.5, 6.6, float("nan"), 6.7]),
            ("Dir_20261209_060000", 2, 2, [180.0, 181.0, float("nan"), 182.0]),
            ("Dspr_20261209_060000", 2, 2, [20.0, 21.0, float("nan"), 22.0]),
            ("Qb_20261209_060000", 2, 2, [0.01, 0.02, float("nan"), 0.03]),
            ("Ssurf_20261209_060000", 2, 2, [0.1, 0.2, -999.0, 0.3]),
        ]
        cmp27.write_mat5(plain, fields)
        with open(plain, "rb") as f:
            raw = f.read()
        hdr, body = raw[:128], raw[128:]
        _t0, n0 = struct.unpack_from("<II", body, 0)
        elem0 = body[:8 + ((n0 + 7) // 8) * 8]
        rest = body[len(elem0):]
        z0 = zlib.compress(elem0[:8 + n0])
        comp_path = os.path.join(self.td, "nonstat_comp.mat")
        with open(comp_path, "wb") as f:
            f.write(hdr + struct.pack("<II", 15, len(z0)) + z0 + rest)
        r = cmp27.evaluate_mat_pair(
            comp_path, plain, cmp27._clean_diag(True), cmp27._clean_diag(False), _tol(),
            required_fields=cmp27.ALL_KNOWN_FIELDS,
        )
        self.assertEqual(r["verdict"], "PASS (bitgleich)")
        self.assertEqual(r["total_bit_diffs"], 0)

    def test_c_circular_dir_wrap(self):
        p_ok = os.path.join(self.td, "dir_ok.mat")
        cmp27.write_mat5(p_ok, cmp27._make_sample_fields(dir_override={200: 0.1}))
        r_ok = cmp27.evaluate_mat_pair(
            p_ok, self.ref, cmp27._clean_diag(True), cmp27._clean_diag(False), _tol(),
            required_fields=cmp27.ALL_KNOWN_FIELDS,
        )
        self.assertEqual(r_ok["verdict"], "PASS (in Toleranz)")
        self.assertIs(r_ok["fields"]["Dir"]["pass"], True)
        self.assertAlmostEqual(r_ok["fields"]["Dir"]["max_abs_deg"], 0.3, places=3)

        p_bad = os.path.join(self.td, "dir_bad.mat")
        cmp27.write_mat5(p_bad, cmp27._make_sample_fields(dir_override={200: 2.8}))
        r_bad = cmp27.evaluate_mat_pair(
            p_bad, self.ref, cmp27._clean_diag(True), cmp27._clean_diag(False), _tol(),
            required_fields=cmp27.ALL_KNOWN_FIELDS,
        )
        self.assertEqual(r_bad["verdict"], "FAIL")
        self.assertIs(r_bad["fields"]["Dir"]["pass"], False)

    def test_d_e05_rtpeak_binswitch_and_spot_pins(self):
        p_low = os.path.join(self.td, "rtp_low.mat")
        cmp27.write_mat5(p_low, cmp27._make_sample_fields(rtp_override={105: 25.0}))
        r_low = cmp27.evaluate_mat_pair(
            p_low, self.ref, cmp27._clean_diag(True), cmp27._clean_diag(False), _tol(),
            required_fields=cmp27.ALL_KNOWN_FIELDS,
        )
        self.assertEqual(r_low["verdict"], "PASS (in Toleranz)")
        self.assertIs(r_low["fields"]["RTpeak"]["pass"], True)

        p_bs = os.path.join(self.td, "rtp_bs.mat")
        cmp27.write_mat5(p_bs, cmp27._make_sample_fields(rtp_override={200: 12.0}))
        r_bs = cmp27.evaluate_mat_pair(
            p_bs, self.ref, cmp27._clean_diag(True), cmp27._clean_diag(False), _tol(),
            required_fields=cmp27.ALL_KNOWN_FIELDS,
        )
        self.assertEqual(r_bs["verdict"], "PASS (in Toleranz)")
        self.assertEqual(r_bs["fields"]["RTpeak"]["binswitch_allowed"], 1)

        r_pin = cmp27.evaluate_mat_pair(
            p_bs, self.ref, cmp27._clean_diag(True), cmp27._clean_diag(False), _tol(),
            spot_pins=[200], required_fields=cmp27.ALL_KNOWN_FIELDS,
        )
        self.assertEqual(r_pin["verdict"], "FAIL")
        self.assertEqual(r_pin["fields"]["RTpeak"]["spot_pin_fails"], 1)

        # Out-of-bounds spot pin MUST FAIL (never silently dropped!)
        r_oob = cmp27.evaluate_mat_pair(
            self.ref, self.ref, cmp27._clean_diag(True), cmp27._clean_diag(False), _tol(),
            spot_pins=[999999], required_fields=cmp27.ALL_KNOWN_FIELDS,
        )
        self.assertEqual(r_oob["verdict"], "FAIL")

        p_hard = os.path.join(self.td, "rtp_hard.mat")
        cmp27.write_mat5(p_hard, cmp27._make_sample_fields(rtp_override={200: 12.0}, tm01_override={200: 6.55}))
        r_hard = cmp27.evaluate_mat_pair(
            p_hard, self.ref, cmp27._clean_diag(True), cmp27._clean_diag(False), _tol(),
            required_fields=cmp27.ALL_KNOWN_FIELDS,
        )
        self.assertEqual(r_hard["verdict"], "FAIL")
        self.assertEqual(r_hard["fields"]["RTpeak"]["non_binswitch_fails"], 1)

    def test_e_dry_mask_and_energy_mask_failures(self):
        p_dry = os.path.join(self.td, "dry_bad.mat")
        cmp27.write_mat5(p_dry, cmp27._make_sample_fields(dep_override={10: 3.0}, hs_override={10: 0.4}))
        r_dry = cmp27.evaluate_mat_pair(
            p_dry, self.ref, cmp27._clean_diag(True), cmp27._clean_diag(False), _tol(),
            required_fields=cmp27.ALL_KNOWN_FIELDS,
        )
        self.assertEqual(r_dry["verdict"], "FAIL")
        self.assertEqual(r_dry["masks"]["stat"]["dry_diff_cells"], 1)

        p_em = os.path.join(self.td, "em_bad.mat")
        cmp27.write_mat5(p_em, cmp27._make_sample_fields(hs_override={110: 0.0005}))
        r_em = cmp27.evaluate_mat_pair(
            p_em, self.ref, cmp27._clean_diag(True), cmp27._clean_diag(False), _tol(),
            required_fields=cmp27.ALL_KNOWN_FIELDS,
        )
        self.assertEqual(r_em["verdict"], "FAIL")
        self.assertEqual(r_em["masks"]["stat"]["energy_edge_flips_gt_hard"], 1)

    def test_f_dissurf_wet_negative_allnan_and_sum(self):
        r_ok = cmp27.evaluate_mat_pair(
            self.ref, self.ref, cmp27._clean_diag(True), cmp27._clean_diag(False), _tol(),
            required_fields=cmp27.ALL_KNOWN_FIELDS,
        )
        self.assertEqual(r_ok["verdict"], "PASS (bitgleich)")

        p_neg = os.path.join(self.td, "ssurf_neg.mat")
        cmp27.write_mat5(p_neg, cmp27._make_sample_fields(ssurf_override={250: -2.0e-6}))
        r_neg = cmp27.evaluate_mat_pair(
            p_neg, self.ref, cmp27._clean_diag(True), cmp27._clean_diag(False), _tol(),
            required_fields=cmp27.ALL_KNOWN_FIELDS,
        )
        self.assertEqual(r_neg["verdict"], "FAIL")
        self.assertEqual(r_neg["fields"]["Ssurf"]["wet_neg_lt_m1e6_cells"], 1)

        # B2: all-wet Ssurf = NaN on BOTH sides MUST FAIL!
        all_nan = {i: float("nan") for i in range(2000)}
        p_allnan = os.path.join(self.td, "ssurf_allnan.mat")
        cmp27.write_mat5(p_allnan, cmp27._make_sample_fields(ssurf_override=all_nan))
        r_nan = cmp27.evaluate_mat_pair(
            p_allnan, p_allnan, cmp27._clean_diag(True), cmp27._clean_diag(False), _tol(),
            required_fields=cmp27.ALL_KNOWN_FIELDS,
        )
        self.assertEqual(r_nan["verdict"], "FAIL")
        self.assertIs(r_nan["fields"]["Ssurf"]["all_wet_exc"], True)

        # Domain sum > 0.2% drift -> FAIL
        p_sum = os.path.join(self.td, "ssurf_sum.mat")
        ov = {i: (0.25 + 0.0001 * i) * 1.004 for i in range(100, 2000)}
        cmp27.write_mat5(p_sum, cmp27._make_sample_fields(ssurf_override=ov))
        r_sum = cmp27.evaluate_mat_pair(
            p_sum, self.ref, cmp27._clean_diag(True), cmp27._clean_diag(False), _tol(),
            required_fields=cmp27.ALL_KNOWN_FIELDS,
        )
        self.assertEqual(r_sum["verdict"], "FAIL")
        self.assertIs(r_sum["fields"]["Ssurf"]["pass"], False)

        # +inf fail-closed
        p_inf = os.path.join(self.td, "hs_inf.mat")
        cmp27.write_mat5(p_inf, cmp27._make_sample_fields(hs_override={200: float("inf")}))
        r_inf = cmp27.evaluate_mat_pair(
            p_inf, self.ref, cmp27._clean_diag(True), cmp27._clean_diag(False), _tol(),
            required_fields=cmp27.ALL_KNOWN_FIELDS,
        )
        self.assertEqual(r_inf["verdict"], "FAIL")

    def test_l0505_ssurf_wet_neg_bit_identical_rule(self):
        """L0505: negative wet Ssurf (<-1e-6) passes ONLY when IEEE-754 bit-identical to wet finite CPU cell."""
        dg = cmp27._clean_diag(True)
        dc = cmp27._clean_diag(False)
        tol = _tol()

        # 1. medano-like: 6 negative wet Ssurf cells, ALL 6 IEEE-754 bit-identical to CPU -> PASS (bitgleich)
        medano_neg = {
            200: -2.0e-6,
            201: -5.5e-6,
            202: -1.2e-5,
            203: -4.7e-5,
            204: -1.42e-4,
            205: -3.1e-4,
        }
        p_med_cpu = os.path.join(self.td, "medano_cpu.mat")
        p_med_gpu = os.path.join(self.td, "medano_gpu.mat")
        cmp27.write_mat5(p_med_cpu, cmp27._make_sample_fields(ssurf_override=medano_neg), header_text="CPU HDR")
        cmp27.write_mat5(p_med_gpu, cmp27._make_sample_fields(ssurf_override=medano_neg), header_text="GPU HDR")
        r_med = cmp27.evaluate_mat_pair(
            p_med_gpu, p_med_cpu, dg, dc, tol, required_fields=cmp27.ALL_KNOWN_FIELDS,
        )
        self.assertEqual(r_med["verdict"], "PASS (bitgleich)")
        self.assertEqual(r_med["total_bit_diffs"], 0)
        sf_med = r_med["fields"]["Ssurf"]
        self.assertIs(sf_med["pass"], True)
        self.assertEqual(sf_med["bit_diffs"], 0)
        self.assertEqual(sf_med["wet_neg"], 6)
        self.assertEqual(sf_med["wet_neg_lt_m1e6_cells"], 6)
        self.assertEqual(sf_med["wet_neg_cpu"], 6)
        self.assertEqual(sf_med["wet_neg_unmatched"], 0)
        exp_min_f32 = struct.unpack("<f", struct.pack("<f", -3.1e-4))[0]
        self.assertEqual(sf_med["min_wet_raw"], exp_min_f32)
        self.assertEqual(sf_med["min_wet_raw_cpu"], exp_min_f32)

        # 1b. 6 bit-identical negative wet Ssurf cells + 1 positive wet cell off by 1 ULP -> PASS (in Toleranz)
        pos_1ulp = cmp27.nextafter_f32(0.25 + 0.0001 * 300, 1)
        ov_pos_1ulp = dict(medano_neg)
        ov_pos_1ulp[300] = pos_1ulp
        p_med_pos1 = os.path.join(self.td, "medano_gpu_pos1ulp.mat")
        cmp27.write_mat5(p_med_pos1, cmp27._make_sample_fields(ssurf_override=ov_pos_1ulp))
        r_pos1 = cmp27.evaluate_mat_pair(
            p_med_pos1, p_med_cpu, dg, dc, tol, required_fields=cmp27.ALL_KNOWN_FIELDS,
        )
        self.assertEqual(r_pos1["verdict"], "PASS (in Toleranz)")
        self.assertIs(r_pos1["fields"]["Ssurf"]["pass"], True)
        self.assertEqual(r_pos1["fields"]["Ssurf"]["bit_diffs"], 1)
        self.assertEqual(r_pos1["fields"]["Ssurf"]["wet_neg"], 6)
        self.assertEqual(r_pos1["fields"]["Ssurf"]["wet_neg_cpu"], 6)
        self.assertEqual(r_pos1["fields"]["Ssurf"]["wet_neg_unmatched"], 0)

        # 2. 1 negative wet cell differing by EXACTLY 1 float32 ULP (+1 or -1 ULP) -> wet_neg_unmatched=1 -> FAIL!
        #    Even though |gpu - cpu| ~ 1e-13 is orders of magnitude inside Ssurf abs tolerance (0.05)!
        for step_label, step in (("plus1ulp", 1), ("minus1ulp", -1)):
            ov_1ulp = dict(medano_neg)
            ov_1ulp[200] = cmp27.nextafter_f32(-2.0e-6, step)
            self.assertLess(ov_1ulp[200], -1.0e-6)
            p_1ulp = os.path.join(self.td, f"medano_neg_{step_label}.mat")
            cmp27.write_mat5(p_1ulp, cmp27._make_sample_fields(ssurf_override=ov_1ulp))
            r_1ulp = cmp27.evaluate_mat_pair(
                p_1ulp, p_med_cpu, dg, dc, tol, required_fields=cmp27.ALL_KNOWN_FIELDS,
            )
            self.assertEqual(r_1ulp["verdict"], "FAIL", msg=step_label)
            sf_1 = r_1ulp["fields"]["Ssurf"]
            self.assertIs(sf_1["pass"], False, msg=step_label)
            self.assertEqual(sf_1["bit_diffs"], 1, msg=step_label)
            self.assertEqual(sf_1["cap_fails"], 0, msg=step_label)
            self.assertEqual(sf_1["frac_within"], 1.0, msg=step_label)
            self.assertEqual(sf_1["wet_neg"], 6, msg=step_label)
            self.assertEqual(sf_1["wet_neg_lt_m1e6_cells"], 6, msg=step_label)
            self.assertEqual(sf_1["wet_neg_cpu"], 6, msg=step_label)
            self.assertEqual(sf_1["wet_neg_unmatched"], 1, msg=step_label)
            self.assertIn("wet_neg=6", sf_1["reason"])
            self.assertIn("wet_neg_cpu=6", sf_1["reason"])
            self.assertIn("wet_neg_unmatched=1", sf_1["reason"])

        # 3. GPU < -1e-6 where CPU is +0.0, -0.0, positive, -5e-7, NaN, or -999.0 -> wet_neg_unmatched=1 -> FAIL!
        for lbl, cpu_val, exp_exc in (
            ("pos_zero", 0.0, 0),
            ("neg_zero", -0.0, 0),
            ("positive", 0.275, 0),
            ("above_thresh", -5.0e-7, 0),
            ("nan", float("nan"), 1),
            ("exc_m999", -999.0, 1),
        ):
            p_c = os.path.join(self.td, f"cpu_case_{lbl}.mat")
            p_g = os.path.join(self.td, f"gpu_case_{lbl}.mat")
            cmp27.write_mat5(p_c, cmp27._make_sample_fields(ssurf_override={250: cpu_val}))
            cmp27.write_mat5(p_g, cmp27._make_sample_fields(ssurf_override={250: -2.0e-6}))
            r_c = cmp27.evaluate_mat_pair(p_g, p_c, dg, dc, tol, required_fields=cmp27.ALL_KNOWN_FIELDS)
            self.assertEqual(r_c["verdict"], "FAIL", msg=lbl)
            sf_c = r_c["fields"]["Ssurf"]
            self.assertIs(sf_c["pass"], False, msg=lbl)
            self.assertEqual(sf_c["exc_diff"], exp_exc, msg=lbl)
            self.assertEqual(sf_c["wet_neg"], 1, msg=lbl)
            self.assertEqual(sf_c["wet_neg_lt_m1e6_cells"], 1, msg=lbl)
            self.assertEqual(sf_c["wet_neg_cpu"], 0, msg=lbl)
            self.assertEqual(sf_c["wet_neg_unmatched"], 1, msg=lbl)

        # 3b. GPU wet with Ssurf=-2e-6 while CPU is DRY (Depth=-1.0, Hsig=NaN) even with identical Ssurf bits -> FAIL!
        p_c_dry = os.path.join(self.td, "cpu_dry_same_ssurf.mat")
        p_g_wet = os.path.join(self.td, "gpu_wet_same_ssurf.mat")
        cmp27.write_mat5(p_c_dry, cmp27._make_sample_fields(ssurf_override={10: -2.0e-6}))
        cmp27.write_mat5(
            p_g_wet,
            cmp27._make_sample_fields(dep_override={10: 5.0}, hs_override={10: 1.5}, ssurf_override={10: -2.0e-6}),
        )
        r_dw = cmp27.evaluate_mat_pair(p_g_wet, p_c_dry, dg, dc, tol, required_fields=cmp27.ALL_KNOWN_FIELDS)
        self.assertEqual(r_dw["verdict"], "FAIL")
        self.assertIs(r_dw["fields"]["Ssurf"]["pass"], False)
        self.assertEqual(r_dw["fields"]["Ssurf"]["bit_diffs"], 0)
        self.assertEqual(r_dw["fields"]["Ssurf"]["wet_neg"], 1)
        self.assertEqual(r_dw["fields"]["Ssurf"]["wet_neg_cpu"], 0)
        self.assertEqual(r_dw["fields"]["Ssurf"]["wet_neg_unmatched"], 1)

        # 4. GPU positive/zero where CPU < -1e-6 -> caught by existing bit_diffs / max_abs / cap parity checks!
        p_c_neg1 = os.path.join(self.td, "cpu_neg1.mat")
        cmp27.write_mat5(p_c_neg1, cmp27._make_sample_fields(ssurf_override={250: -2.0e-6}))

        p_g_zero = os.path.join(self.td, "gpu_zero_vs_neg.mat")
        cmp27.write_mat5(p_g_zero, cmp27._make_sample_fields(ssurf_override={250: 0.0}))
        r_gz = cmp27.evaluate_mat_pair(p_g_zero, p_c_neg1, dg, dc, tol, required_fields=cmp27.ALL_KNOWN_FIELDS)
        self.assertEqual(r_gz["verdict"], "PASS (in Toleranz)")
        self.assertEqual(r_gz["fields"]["Ssurf"]["bit_diffs"], 1)
        self.assertGreater(r_gz["fields"]["Ssurf"]["max_abs"], 1.0e-6)
        self.assertEqual(r_gz["fields"]["Ssurf"]["wet_neg"], 0)
        self.assertEqual(r_gz["fields"]["Ssurf"]["wet_neg_cpu"], 1)
        self.assertEqual(r_gz["fields"]["Ssurf"]["wet_neg_unmatched"], 0)

        p_g_bigpos = os.path.join(self.td, "gpu_bigpos_vs_neg.mat")
        cmp27.write_mat5(p_g_bigpos, cmp27._make_sample_fields(ssurf_override={250: 2.0}))
        r_gb = cmp27.evaluate_mat_pair(p_g_bigpos, p_c_neg1, dg, dc, tol, required_fields=cmp27.ALL_KNOWN_FIELDS)
        self.assertEqual(r_gb["verdict"], "FAIL")
        self.assertEqual(r_gb["fields"]["Ssurf"]["cap_fails"], 1)
        self.assertEqual(r_gb["fields"]["Ssurf"]["wet_neg"], 0)
        self.assertEqual(r_gb["fields"]["Ssurf"]["wet_neg_cpu"], 1)
        self.assertEqual(r_gb["fields"]["Ssurf"]["wet_neg_unmatched"], 0)

        # 5. Non-stationary Ssurf_<timestamp> AND f64 MAT-5 bit-identical PASS / 1-ULP FAIL
        ns_base = [
            ("Depth", 2, 2, [5.0, 6.0, -999.0, 7.0]),
            ("Hsig_20261209_060000", 2, 2, [1.2, 1.3, float("nan"), 1.4]),
            ("RTpeak_20261209_060000", 2, 2, [8.0, 8.1, float("nan"), 8.2]),
            ("Tm01_20261209_060000", 2, 2, [6.5, 6.6, float("nan"), 6.7]),
            ("Dir_20261209_060000", 2, 2, [180.0, 181.0, float("nan"), 182.0]),
            ("Dspr_20261209_060000", 2, 2, [20.0, 21.0, float("nan"), 22.0]),
            ("Qb_20261209_060000", 2, 2, [0.01, 0.02, float("nan"), 0.03]),
            ("Ssurf_20261209_060000", 2, 2, [-2.5e-5, 0.2, -999.0, 0.3]),
        ]
        ns_1ulp = list(ns_base[:-1]) + [
            ("Ssurf_20261209_060000", 2, 2, [cmp27.nextafter_f32(-2.5e-5, 1), 0.2, -999.0, 0.3]),
        ]
        p_ns_c = os.path.join(self.td, "ns_cpu.mat")
        p_ns_g_ok = os.path.join(self.td, "ns_gpu_ok.mat")
        p_ns_g_bad = os.path.join(self.td, "ns_gpu_1ulp.mat")
        cmp27.write_mat5(p_ns_c, ns_base)
        cmp27.write_mat5(p_ns_g_ok, ns_base)
        cmp27.write_mat5(p_ns_g_bad, ns_1ulp)
        r_ns_ok = cmp27.evaluate_mat_pair(p_ns_g_ok, p_ns_c, dg, dc, tol, required_fields=cmp27.ALL_KNOWN_FIELDS)
        self.assertEqual(r_ns_ok["verdict"], "PASS (bitgleich)")
        self.assertEqual(r_ns_ok["fields"]["Ssurf_20261209_060000"]["wet_neg"], 1)
        self.assertEqual(r_ns_ok["fields"]["Ssurf_20261209_060000"]["wet_neg_cpu"], 1)
        self.assertEqual(r_ns_ok["fields"]["Ssurf_20261209_060000"]["wet_neg_unmatched"], 0)
        r_ns_bad = cmp27.evaluate_mat_pair(p_ns_g_bad, p_ns_c, dg, dc, tol, required_fields=cmp27.ALL_KNOWN_FIELDS)
        self.assertEqual(r_ns_bad["verdict"], "FAIL")
        self.assertEqual(r_ns_bad["fields"]["Ssurf_20261209_060000"]["wet_neg_unmatched"], 1)

        # f64 MAT-5 test (miDOUBLE=9, mxDOUBLE_CLASS=6)
        def _write_mat5_f64(path, arrays):
            hdr = b"MATLAB 5.0 MAT-file, f64 test".ljust(116, b" ") + b"\x00" * 8 + struct.pack("<H", 0x0100) + b"IM"
            chunks = [hdr]
            for name, nrow, ncol, vals in arrays:
                raw = struct.pack(f"<{len(vals)}d", *vals)
                flags = struct.pack("<IIII", 6, 8, 6, 0)
                dims = struct.pack("<IIii", 5, 8, nrow, ncol)
                nb = name.encode("latin-1")
                if len(nb) <= 4:
                    name_elem = struct.pack("<HH", 1, len(nb)) + nb + b"\x00" * (4 - len(nb))
                else:
                    name_elem = struct.pack("<II", 1, len(nb)) + cmp27._pad8(nb)
                data_elem = struct.pack("<II", 9, len(raw)) + cmp27._pad8(raw)
                payload = flags + dims + name_elem + data_elem
                chunks.append(struct.pack("<II", 14, len(payload)) + payload)
            with open(path, "wb") as f:
                for ch in chunks:
                    f.write(ch)

        f64_base = [
            ("Depth", 2, 2, [5.0, 6.0, -999.0, 7.0]),
            ("Hsig", 2, 2, [1.2, 1.3, float("nan"), 1.4]),
            ("RTpeak", 2, 2, [8.0, 8.1, float("nan"), 8.2]),
            ("Tm01", 2, 2, [6.5, 6.6, float("nan"), 6.7]),
            ("Dir", 2, 2, [180.0, 181.0, float("nan"), 182.0]),
            ("Dspr", 2, 2, [20.0, 21.0, float("nan"), 22.0]),
            ("Qb", 2, 2, [0.01, 0.02, float("nan"), 0.03]),
            ("Ssurf", 2, 2, [-2.0e-6, 0.2, -999.0, 0.3]),
        ]
        f64_1ulp = list(f64_base[:-1]) + [
            ("Ssurf", 2, 2, [math.nextafter(-2.0e-6, -math.inf), 0.2, -999.0, 0.3]),
        ]
        p_f64_c = os.path.join(self.td, "f64_cpu.mat")
        p_f64_ok = os.path.join(self.td, "f64_gpu_ok.mat")
        p_f64_bad = os.path.join(self.td, "f64_gpu_bad.mat")
        _write_mat5_f64(p_f64_c, f64_base)
        _write_mat5_f64(p_f64_ok, f64_base)
        _write_mat5_f64(p_f64_bad, f64_1ulp)
        r_f64_ok = cmp27.evaluate_mat_pair(p_f64_ok, p_f64_c, dg, dc, tol, required_fields=cmp27.ALL_KNOWN_FIELDS)
        self.assertEqual(r_f64_ok["verdict"], "PASS (bitgleich)")
        self.assertEqual(r_f64_ok["fields"]["Ssurf"]["wet_neg"], 1)
        self.assertEqual(r_f64_ok["fields"]["Ssurf"]["wet_neg_cpu"], 1)
        self.assertEqual(r_f64_ok["fields"]["Ssurf"]["wet_neg_unmatched"], 0)
        r_f64_bad = cmp27.evaluate_mat_pair(p_f64_bad, p_f64_c, dg, dc, tol, required_fields=cmp27.ALL_KNOWN_FIELDS)
        self.assertEqual(r_f64_bad["verdict"], "FAIL")
        self.assertEqual(r_f64_bad["fields"]["Ssurf"]["wet_neg_unmatched"], 1)

        # 6. Non-Ssurf nonnegative fields (Hsig, Tm01) negative GPU wet cell against positive ref still FAIL!
        p_hs_neg = os.path.join(self.td, "hs_neg.mat")
        cmp27.write_mat5(p_hs_neg, cmp27._make_sample_fields(hs_override={250: -0.02}))
        r_hs_neg = cmp27.evaluate_mat_pair(p_hs_neg, self.ref, dg, dc, tol, required_fields=cmp27.ALL_KNOWN_FIELDS)
        self.assertEqual(r_hs_neg["verdict"], "FAIL")
        self.assertIs(r_hs_neg["fields"]["Hsig"]["pass"], False)
        self.assertNotIn("wet_neg_unmatched", r_hs_neg["fields"]["Hsig"])

        p_tm_neg = os.path.join(self.td, "tm_neg.mat")
        cmp27.write_mat5(p_tm_neg, cmp27._make_sample_fields(tm01_override={250: -0.05}))
        r_tm_neg = cmp27.evaluate_mat_pair(p_tm_neg, self.ref, dg, dc, tol, required_fields=cmp27.ALL_KNOWN_FIELDS)
        self.assertEqual(r_tm_neg["verdict"], "FAIL")
        self.assertIs(r_tm_neg["fields"]["Tm01"]["pass"], False)
        self.assertNotIn("wet_neg_unmatched", r_tm_neg["fields"]["Tm01"])

        # 7. summary.md transparently shows wet_neg, wet_neg_cpu, and wet_neg_unmatched
        summary_p = os.path.join(self.td, "summary_ssurf.md")
        rep = {
            "updated_utc": "2026-12-14T02:00:00Z",
            "summary": {
                "overall_verdict": "FAIL",
                "total_basins": 2,
                "pass_bitgleich": 1,
                "pass_in_toleranz": 0,
                "fail": 1,
            },
            "basins": {
                "medano": {
                    "verdict": "PASS (bitgleich)",
                    "modes": {
                        "with_dissurf": {
                            "verdict": "PASS (bitgleich)",
                            "total_bit_diffs": 0,
                            "mat_results": {"child.mat": r_med},
                        },
                    },
                    "dissurf_invariance": {"applicable": False},
                    "gpu": {"with_dissurf": {"wall_s": 1.0, "peak_vram_mib": 512.0}},
                    "cpu": {"with_dissurf": {"wall_s": 2.0}},
                    "failures": [],
                },
                "bad_basin": {
                    "verdict": "FAIL",
                    "modes": {
                        "with_dissurf": {
                            "verdict": "FAIL",
                            "total_bit_diffs": 1,
                            "mat_results": {"child.mat": r_1ulp},
                        },
                    },
                    "dissurf_invariance": {"applicable": False},
                    "gpu": {"with_dissurf": {"wall_s": 1.0, "peak_vram_mib": 512.0}},
                    "cpu": {"with_dissurf": {"wall_s": 2.0}},
                    "failures": [f"[with_dissurf] child.mat: {x}" for x in r_1ulp["failures"]],
                },
            },
        }
        cmp27.write_summary_md(summary_p, rep)
        with open(summary_p, encoding="utf-8") as f:
            sm_txt = f.read()
        self.assertIn("6/6/0", sm_txt)
        self.assertIn("6/6/1", sm_txt)
        self.assertIn("wet_neg=6", sm_txt)
        self.assertIn("wet_neg_cpu=6", sm_txt)
        self.assertIn("wet_neg_unmatched=0", sm_txt)
        self.assertIn("wet_neg_unmatched=1", sm_txt)

    def test_l0505_r2_pass1_critic_a1_a2_a3_and_inf_counts(self):
        """Pass-1 critic regressions: A1 non-Ssurf nonnegativity, A2 dup canonical key, A3 transposed shape, Inf counts."""
        dg = cmp27._clean_diag(True)
        dc = cmp27._clean_diag(False)
        tol = _tol()

        # --- A1: Non-Ssurf nonnegative fields (Hsig, RTpeak, Tm01, Dspr, Qb) MUST FAIL on wet < 0 ---
        # (a) Tolerance-bypass probe: GPU=-2e-6 vs CPU=0.0 at wet idx 250 (well inside abs tol!) -> FAIL!
        # (b) Bit-equality-shortcut probe: GPU=-2e-6 vs CPU=-2e-6 (bdiff==0!) at wet idx 250 -> FAIL!
        # (c) Low-energy wet cell probe for RTpeak (idx 105, Hs=0.02<0.05) and Dspr (idx 105, Hs=0.0005<=0.001) -> FAIL!
        # (d) IEEE -0.0 MUST NOT false-fail!
        for field_name, kw_name in (
            ("Hsig", "hs_override"),
            ("RTpeak", "rtp_override"),
            ("Tm01", "tm01_override"),
            ("Dspr", "dspr_override"),
            ("Qb", "qb_override"),
        ):
            p_cpu0 = os.path.join(self.td, f"a1_{field_name}_cpu0.mat")
            p_gpuneg = os.path.join(self.td, f"a1_{field_name}_gpuneg.mat")
            p_gpunz = os.path.join(self.td, f"a1_{field_name}_gpunz.mat")
            cmp27.write_mat5(p_cpu0, cmp27._make_sample_fields(**{kw_name: {250: 0.0}}))
            cmp27.write_mat5(p_gpuneg, cmp27._make_sample_fields(**{kw_name: {250: -2.0e-6}}))
            cmp27.write_mat5(p_gpunz, cmp27._make_sample_fields(**{kw_name: {250: -0.0}}))

            # Tolerance bypass probe (GPU -2e-6 vs CPU 0.0)
            r_tol = cmp27.evaluate_mat_pair(p_gpuneg, p_cpu0, dg, dc, tol, required_fields=cmp27.ALL_KNOWN_FIELDS)
            self.assertEqual(r_tol["verdict"], "FAIL", msg=f"A1 tol bypass {field_name}")
            self.assertIs(r_tol["fields"][field_name]["pass"], False, msg=f"A1 tol pass {field_name}")
            self.assertEqual(r_tol["fields"][field_name]["wet_neg"], 1, msg=f"A1 tol count {field_name}")
            self.assertIn("wet_neg=1", r_tol["fields"][field_name]["reason"])

            # Bit-equality shortcut probe (GPU -2e-6 vs CPU -2e-6, bdiff==0)
            r_eq = cmp27.evaluate_mat_pair(p_gpuneg, p_gpuneg, dg, dc, tol, required_fields=cmp27.ALL_KNOWN_FIELDS)
            self.assertEqual(r_eq["verdict"], "FAIL", msg=f"A1 bdiff0 bypass {field_name}")
            self.assertIs(r_eq["fields"][field_name]["pass"], False, msg=f"A1 bdiff0 pass {field_name}")
            self.assertEqual(r_eq["fields"][field_name]["bit_diffs"], 0, msg=f"A1 bdiff0 diffs {field_name}")
            self.assertEqual(r_eq["fields"][field_name]["wet_neg"], 1, msg=f"A1 bdiff0 count {field_name}")

            # Signed -0.0 on both sides must NOT trigger wet_neg
            r_nz = cmp27.evaluate_mat_pair(p_gpunz, p_gpunz, dg, dc, tol, required_fields=cmp27.ALL_KNOWN_FIELDS)
            self.assertEqual(r_nz["verdict"], "PASS (bitgleich)", msg=f"A1 -0.0 {field_name}")
            self.assertEqual(r_nz["fields"][field_name]["wet_neg"], 0, msg=f"A1 -0.0 count {field_name}")

        # Low-energy wet cell (below E05 / energy_mask threshold) negative in RTpeak & Dspr MUST STILL FAIL!
        p_rtp_lo = os.path.join(self.td, "a1_rtp_low_hs_neg.mat")
        cmp27.write_mat5(p_rtp_lo, cmp27._make_sample_fields(rtp_override={105: -2.0e-6}))
        r_rtp_lo = cmp27.evaluate_mat_pair(p_rtp_lo, p_rtp_lo, dg, dc, tol, required_fields=cmp27.ALL_KNOWN_FIELDS)
        self.assertEqual(r_rtp_lo["verdict"], "FAIL")
        self.assertEqual(r_rtp_lo["fields"]["RTpeak"]["wet_neg"], 1)

        p_dspr_lo = os.path.join(self.td, "a1_dspr_low_hs_neg.mat")
        cmp27.write_mat5(p_dspr_lo, cmp27._make_sample_fields(hs_override={105: 0.0005}, dspr_override={105: -2.0e-6}))
        r_dspr_lo = cmp27.evaluate_mat_pair(p_dspr_lo, p_dspr_lo, dg, dc, tol, required_fields=cmp27.ALL_KNOWN_FIELDS)
        self.assertEqual(r_dspr_lo["verdict"], "FAIL")
        self.assertEqual(r_dspr_lo["fields"]["Dspr"]["wet_neg"], 1)

        # --- A2: Duplicate canonical key per suffix ('Ssurf' + lowercase 'ssurf') MUST FAIL CLOSED! ---
        base_cpu = cmp27._make_sample_fields(ssurf_override={250: -2.0e-6})
        base_gpu = cmp27._make_sample_fields(ssurf_override={250: cmp27.nextafter_f32(-2.0e-6, 1)})
        # Identical lowercase 'ssurf' added to BOTH files previously overwrote 'Ssurf' and hid the 1-ULP diff!
        clean_ssurf_vals = [e[3] for e in cmp27._make_sample_fields() if e[0] == "Ssurf"][0]
        p_dup_cpu = os.path.join(self.td, "a2_dup_cpu.mat")
        p_dup_gpu = os.path.join(self.td, "a2_dup_gpu.mat")
        cmp27.write_mat5(p_dup_cpu, base_cpu + [("ssurf", 50, 40, clean_ssurf_vals)])
        cmp27.write_mat5(p_dup_gpu, base_gpu + [("ssurf", 50, 40, clean_ssurf_vals)])
        r_dup = cmp27.evaluate_mat_pair(p_dup_gpu, p_dup_cpu, dg, dc, tol, required_fields=cmp27.ALL_KNOWN_FIELDS)
        self.assertEqual(r_dup["verdict"], "FAIL")
        self.assertIsNone(r_dup["total_bit_diffs"])
        self.assertTrue(any("duplicate canonical" in msg for msg in r_dup["failures"]), str(r_dup["failures"]))
        # Also rejected in _check_mat5_required_fields and check_dissurf_7field_invariance!
        self.assertTrue(cmp27._check_mat5_required_fields(p_dup_cpu, cmp27.ALL_KNOWN_FIELDS))
        p_nodis = os.path.join(self.td, "a2_nodis.mat")
        cmp27.write_mat5(p_nodis, cmp27._make_sample_fields(include_ssurf=False))
        inv_dup = cmp27.check_dissurf_7field_invariance(p_dup_cpu, p_nodis)
        self.assertIs(inv_dup["pass"], False)

        # --- A3: Transposed field vs mask dimensions (40x50 Ssurf vs 50x40 Depth/masks) MUST FAIL CLOSED! ---
        def _transpose_field(fields_list, target_name, new_nrow, new_ncol):
            return [
                (nm, new_nrow, new_ncol, vals) if nm == target_name else (nm, nr, nc, vals)
                for (nm, nr, nc, vals) in fields_list
            ]

        tr_cpu = _transpose_field(cmp27._make_sample_fields(ssurf_override={80: -2.0e-6}), "Ssurf", 40, 50)
        tr_gpu = _transpose_field(
            cmp27._make_sample_fields(ssurf_override={80: cmp27.nextafter_f32(-2.0e-6, 1)}), "Ssurf", 40, 50
        )
        p_tr_cpu = os.path.join(self.td, "a3_tr_cpu.mat")
        p_tr_gpu = os.path.join(self.td, "a3_tr_gpu.mat")
        cmp27.write_mat5(p_tr_cpu, tr_cpu)
        cmp27.write_mat5(p_tr_gpu, tr_gpu)
        r_tr = cmp27.evaluate_mat_pair(p_tr_gpu, p_tr_cpu, dg, dc, tol, required_fields=cmp27.ALL_KNOWN_FIELDS)
        self.assertEqual(r_tr["verdict"], "FAIL")
        self.assertIsNone(r_tr["total_bit_diffs"])
        self.assertTrue(any("grid_shape" in msg for msg in r_tr["failures"]), str(r_tr["failures"]))
        # Identical transposed 40x50 Ssurf on both sides MUST ALSO FAIL!
        r_tr_eq = cmp27.evaluate_mat_pair(p_tr_cpu, p_tr_cpu, dg, dc, tol, required_fields=cmp27.ALL_KNOWN_FIELDS)
        self.assertEqual(r_tr_eq["verdict"], "FAIL")
        self.assertIsNone(r_tr_eq["total_bit_diffs"])
        self.assertTrue(cmp27._check_mat5_required_fields(p_tr_cpu, cmp27.ALL_KNOWN_FIELDS))

        # --- Bonus: Inf fail-closed still reports Ssurf wet_neg counts + JSON-strict finite min_wet_raw ---
        p_ss_inf_g = os.path.join(self.td, "bonus_ssurf_neginf_g.mat")
        p_ss_inf_c = os.path.join(self.td, "bonus_ssurf_posinf_c.mat")
        cmp27.write_mat5(p_ss_inf_g, cmp27._make_sample_fields(ssurf_override={200: -2.0e-6, 201: float("-inf")}))
        cmp27.write_mat5(p_ss_inf_c, cmp27._make_sample_fields(ssurf_override={200: -2.0e-6, 201: float("inf")}))
        r_ss_inf = cmp27.evaluate_mat_pair(p_ss_inf_g, p_ss_inf_c, dg, dc, tol, required_fields=cmp27.ALL_KNOWN_FIELDS)
        self.assertEqual(r_ss_inf["verdict"], "FAIL")
        sf_inf = r_ss_inf["fields"]["Ssurf"]
        self.assertIs(sf_inf["pass"], False)
        self.assertEqual(sf_inf["inf_cells"], 1)
        self.assertEqual(sf_inf["wet_neg"], 2)
        self.assertEqual(sf_inf["wet_neg_lt_m1e6_cells"], 2)
        self.assertEqual(sf_inf["wet_neg_cpu"], 1)
        self.assertEqual(sf_inf["wet_neg_unmatched"], 1)
        # Must remain strictly JSON-compliant (no -inf in min_wet_raw!)
        self.assertTrue(ev.is_exact_num(sf_inf["min_wet_raw"]))
        self.assertTrue(ev.is_exact_num(sf_inf["min_wet_raw_cpu"]))
        ev.dumps_strict(r_ss_inf)

        # Bit-identical -inf on both sides in Ssurf STILL counts as unmatched + inf_cells=1 + FAIL!
        r_ss_neginf_eq = cmp27.evaluate_mat_pair(
            p_ss_inf_g, p_ss_inf_g, dg, dc, tol, required_fields=cmp27.ALL_KNOWN_FIELDS
        )
        self.assertEqual(r_ss_neginf_eq["verdict"], "FAIL")
        self.assertEqual(r_ss_neginf_eq["fields"]["Ssurf"]["wet_neg_unmatched"], 1)
        ev.dumps_strict(r_ss_neginf_eq)

    def test_b2_missing_required_observables_and_missing_accuracy_fail(self):
        # Hsig-only identical pair (missing Depth and other 6 fields) MUST FAIL!
        p_hsonly = os.path.join(self.td, "hsonly.mat")
        cmp27.write_mat5(p_hsonly, [("Hsig", 2, 2, [1.0, 1.1, 1.2, 1.3])])
        r = cmp27.evaluate_mat_pair(
            p_hsonly, p_hsonly, cmp27._clean_diag(True), cmp27._clean_diag(False), _tol(),
            required_fields=cmp27.SEVEN_CORE_FIELDS,
        )
        self.assertEqual(r["verdict"], "FAIL")
        self.assertIs(r["preconditions"]["depth_ok"], False)

        # Missing accuracy_pct on BOTH sides MUST FAIL!
        dg = cmp27._clean_diag(True)
        dc = cmp27._clean_diag(False)
        dg["accuracy_pct"] = None
        dc["accuracy_pct"] = None
        r_acc = cmp27.evaluate_mat_pair(
            self.ref, self.ref, dg, dc, _tol(), required_fields=cmp27.ALL_KNOWN_FIELDS
        )
        self.assertEqual(r_acc["verdict"], "FAIL")
        self.assertIs(r_acc["preconditions"]["accuracy_ok"], False)

    def test_g_dissurf_7field_0bit_invariance_and_1field_reject(self):
        p_no = os.path.join(self.td, "nodis.mat")
        cmp27.write_mat5(p_no, cmp27._make_sample_fields(include_ssurf=False))
        ok = cmp27.check_dissurf_7field_invariance(self.ref, p_no)
        self.assertIs(ok["pass"], True)
        self.assertEqual(ok["total_bit_diffs"], 0)
        self.assertEqual(set(ok["checked_fields"]), set(cmp27.SEVEN_CORE_FIELDS))

        # 1-ULP tamper in Qb kills invariance immediately
        one_ulp_qb = cmp27.nextafter_f32(0.12, 1)
        p_bad = os.path.join(self.td, "nodis_tamper.mat")
        cmp27.write_mat5(p_bad, cmp27._make_sample_fields(qb_override={200: one_ulp_qb}, include_ssurf=False))
        bad = cmp27.check_dissurf_7field_invariance(self.ref, p_bad)
        self.assertIs(bad["pass"], False)
        self.assertEqual(bad["total_bit_diffs"], 1)
        self.assertEqual(bad["checked_fields"]["Qb"], 1)

        # B2: 1-field pair MUST FAIL invariance (must require ALL 7 core fields + Ssurf!)
        p_one = os.path.join(self.td, "one_field.mat")
        cmp27.write_mat5(p_one, [("Hsig", 2, 2, [1.0, 1.1, 1.2, 1.3])])
        bad_one = cmp27.check_dissurf_7field_invariance(p_one, p_one)
        self.assertIs(bad_one["pass"], False)

    def test_b1_real_swg_jsonl_and_dual_witness_negatives(self):
        def _mk_dir(name, jsonl_text, print_text):
            d = os.path.join(self.td, name)
            os.makedirs(d)
            if jsonl_text is not None:
                with open(os.path.join(d, "swg_run.jsonl"), "w", encoding="utf-8") as f:
                    f.write(jsonl_text)
            if print_text is not None:
                with open(os.path.join(d, "PRINT"), "w", encoding="utf-8") as f:
                    f.write(print_text)
            with open(os.path.join(d, "norm_end"), "w", encoding="utf-8") as f:
                f.write("")
            return d

        good_print_1 = " SWG: solve backend=cuda reason=ok\n accuracy OK in  99.20 % of wet grid points ( 98.00 % required)\n"
        good_print_2 = (
            " SWG: solve backend=cuda reason=ok\n"
            " SWG: solve backend=cuda reason=ok\n"
            " accuracy OK in  99.20 % of wet grid points ( 98.00 % required)\n"
        )

        # Real type="run" header + 1 CUDA dispatch + matching PRINT -> admitted=True, backend="cuda"
        d_ok1 = _mk_dir("b1_ok1", cmp27.make_real_swg_jsonl(), good_print_1)
        r_ok1 = cmp27.parse_run_diagnostics(d_ok1, expect_gpu=True)
        self.assertIs(r_ok1["admitted"], True)
        self.assertEqual(r_ok1["backend"], "cuda")
        self.assertEqual(r_ok1["swg_solve_count"], 1)
        self.assertEqual(r_ok1["witness_errors"], [])

        # Real type="run" header + 2 CUDA dispatches + 2 PRINT witnesses -> PASS
        d_ok2 = _mk_dir(
            "b1_ok2",
            cmp27.make_real_swg_jsonl([
                {"type": "dispatch", "n": 1, "backend": "cuda", "advance_status": 0, "gpu_admitted": True, "restored": False, "error": None},
                {"type": "dispatch", "n": 2, "backend": "cuda", "advance_status": 0, "gpu_admitted": True, "restored": False, "error": None},
            ]),
            good_print_2,
        )
        r_ok2 = cmp27.parse_run_diagnostics(d_ok2, expect_gpu=True)
        self.assertIs(r_ok2["admitted"], True)
        self.assertEqual(r_ok2["swg_solve_count"], 2)

        # Missing swg_run.jsonl WITH valid CUDA PRINT -> MUST FAIL (no fallback to 1 witness!)
        d_no_j = _mk_dir("b1_no_jsonl", None, good_print_1)
        r_no_j = cmp27.parse_run_diagnostics(d_no_j, expect_gpu=True)
        self.assertIs(r_no_j["admitted"], False)

        # Malformed swg_run.jsonl WITH valid CUDA PRINT -> MUST FAIL!
        d_bad_j = _mk_dir("b1_bad_jsonl", "{broken json\n", good_print_1)
        r_bad_j = cmp27.parse_run_diagnostics(d_bad_j, expect_gpu=True)
        self.assertIs(r_bad_j["admitted"], False)

        # Missing type="run" header -> MUST FAIL!
        d_no_hdr = _mk_dir(
            "b1_no_hdr",
            '{"type":"dispatch","n":1,"backend":"cuda","advance_status":0,"gpu_admitted":true,"error":null}\n',
            good_print_1,
        )
        r_no_hdr = cmp27.parse_run_diagnostics(d_no_hdr, expect_gpu=True)
        self.assertIs(r_no_hdr["admitted"], False)

        # Mixed CPU + CUDA dispatches -> MUST FAIL!
        d_mix = _mk_dir(
            "b1_mixed",
            cmp27.make_real_swg_jsonl([
                {"type": "dispatch", "n": 1, "backend": "cpu", "advance_status": 0, "gpu_admitted": True, "restored": False, "error": None},
                {"type": "dispatch", "n": 2, "backend": "cuda", "advance_status": 0, "gpu_admitted": True, "restored": False, "error": None},
            ]),
            good_print_2,
        )
        r_mix = cmp27.parse_run_diagnostics(d_mix, expect_gpu=True)
        self.assertIs(r_mix["admitted"], False)

        # Valid swg_run.jsonl WITH missing PRINT witness -> MUST FAIL!
        d_no_p = _mk_dir("b1_no_print", cmp27.make_real_swg_jsonl(), " accuracy OK in  99.20 % of wet grid points ( 98.00 % required)\n")
        r_no_p = cmp27.parse_run_diagnostics(d_no_p, expect_gpu=True)
        self.assertIs(r_no_p["admitted"], False)

        # Valid swg_run.jsonl (1 dispatch) vs PRINT (2 witnesses) -> count mismatch MUST FAIL!
        d_cnt = _mk_dir("b1_cnt_mismatch", cmp27.make_real_swg_jsonl(), good_print_2)
        r_cnt = cmp27.parse_run_diagnostics(d_cnt, expect_gpu=True)
        self.assertIs(r_cnt["admitted"], False)

    def test_s2_hard_preconditions_fail_closed(self):
        d_bad = cmp27._clean_diag(True)
        d_bad["norm_end"] = False
        r = cmp27.evaluate_mat_pair(self.ref, self.ref, d_bad, cmp27._clean_diag(False), _tol(), required_fields=cmp27.ALL_KNOWN_FIELDS)
        self.assertEqual(r["verdict"], "FAIL")

        d_bad = cmp27._clean_diag(True)
        d_bad["errfile_lines"] = ["Severe error: bad"]
        r = cmp27.evaluate_mat_pair(self.ref, self.ref, d_bad, cmp27._clean_diag(False), _tol(), required_fields=cmp27.ALL_KNOWN_FIELDS)
        self.assertEqual(r["verdict"], "FAIL")

        d_bad = cmp27._clean_diag(True)
        d_bad["boundary_values_ignored_count"] = 1
        r = cmp27.evaluate_mat_pair(self.ref, self.ref, d_bad, cmp27._clean_diag(False), _tol(), required_fields=cmp27.ALL_KNOWN_FIELDS)
        self.assertEqual(r["verdict"], "FAIL")

        d_bad = cmp27._clean_diag(True)
        d_bad["accuracy_pct"] = 97.90
        r = cmp27.evaluate_mat_pair(self.ref, self.ref, d_bad, cmp27._clean_diag(False), _tol(), required_fields=cmp27.ALL_KNOWN_FIELDS)
        self.assertEqual(r["verdict"], "FAIL")

        dg = cmp27._clean_diag(True)
        dc = cmp27._clean_diag(False)
        dg["solver_removed_count"] = 1
        dg["solver_removed_coords"] = [[10, 20]]
        dc["solver_removed_count"] = 1
        dc["solver_removed_coords"] = [[11, 20]]
        r = cmp27.evaluate_mat_pair(self.ref, self.ref, dg, dc, _tol(), required_fields=cmp27.ALL_KNOWN_FIELDS)
        self.assertEqual(r["verdict"], "FAIL")
        self.assertEqual(r["preconditions"]["solver_removed_diff"], 2)

        p_dep = os.path.join(self.td, "dep_bad.mat")
        cmp27.write_mat5(p_dep, cmp27._make_sample_fields(dep_override={200: 7.001}))
        r = cmp27.evaluate_mat_pair(p_dep, self.ref, cmp27._clean_diag(True), cmp27._clean_diag(False), _tol(), required_fields=cmp27.ALL_KNOWN_FIELDS)
        self.assertEqual(r["verdict"], "FAIL")
        self.assertIs(r["preconditions"]["depth_ok"], False)


class TestRunnerIsolationLockAndDeadlines(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.mkdtemp(prefix="swg_t_run27_")
        # Stub nvidia-smi telemetry so clean CPU-only unit runs make ZERO GPU queries
        p_vram = mock.patch.object(cmp27, "sample_nvidia_smi_mem_mib", return_value=None)
        p_vram.start()
        self.addCleanup(p_vram.stop)

    def tearDown(self):
        shutil.rmtree(self.td, ignore_errors=True)

    def _make_valid_pkg(self, name="pkg_ok", basins=("b1",)):
        pkg_dir = os.path.join(self.td, name)
        for bn in basins:
            bd = os.path.join(pkg_dir, "basins", bn)
            os.makedirs(bd, exist_ok=True)
            with open(os.path.join(bd, "bottom.bot"), "w", encoding="ascii") as f:
                f.write("10.0 10.0\n")
            with open(os.path.join(bd, "child_with_dissurf.swn"), "w", encoding="ascii") as f:
                f.write("BLOCK 'COMPGRID' NOHEAD 'child.mat' LAYOUT 3 DEPTH HSIGN RTP TM01 DIR DSPR QB DISSURF\n")
            with open(os.path.join(bd, "child_no_dissurf.swn"), "w", encoding="ascii") as f:
                f.write("BLOCK 'COMPGRID' NOHEAD 'child.mat' LAYOUT 3 DEPTH HSIGN RTP TM01 DIR DSPR QB\n")
        return pkg_dir

    def _make_mock_exe(
        self, name, is_gpu, write_mat=True, write_acc=True, hsig_only=False, sleep_s=0.0, exit_rc=0,
        ssurf_override=None,
    ):
        p = os.path.join(self.td, name)
        print_lines = []
        if is_gpu:
            print_lines.append(" SWG: solve backend=cuda reason=ok\\n")
        if write_acc:
            print_lines.append(" accuracy OK in  99.20 % of wet grid points ( 98.00 % required)\\n")
        else:
            print_lines.append(" SWAN finished without accuracy line\\n")
        print_body = "".join(print_lines)
        lines = [
            f"#!{sys.executable}",
            "import sys, time",
            f"sys.path.insert(0, {os.path.join(ROOT, 'scripts')!r})",
            "import compare_27basins_1h as c",
        ]
        if sleep_s > 0:
            lines.append(f"time.sleep({sleep_s!r})")
        lines.append("deck = open('INPUT', encoding='ascii').read()")
        lines.append("inc = 'DISSURF' in deck")
        if write_mat:
            if hsig_only:
                lines.append("c.write_mat5('child.mat', [('Hsig', 2, 2, [1.0, 1.1, 1.2, 1.3])])")
            else:
                lines.append(
                    f"c.write_mat5('child.mat', c._make_sample_fields(ssurf_override={ssurf_override!r}, include_ssurf=inc))"
                )
        lines.append(f"open('PRINT', 'w').write({print_body!r})")
        if is_gpu:
            lines.append("open('swg_run.jsonl', 'w').write(c.make_real_swg_jsonl())")
        lines.append("open('norm_end', 'w').write('')")
        if exit_rc != 0:
            lines.append(f"sys.exit({exit_rc})")
        with open(p, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        os.chmod(p, 0o755)
        return p

    def test_cpu_submasks_and_errors(self):
        self.assertEqual(cmp27.slice_cpu_masks("14,15,30,31", 1), ["14", "15", "30", "31"])
        self.assertEqual(cmp27.slice_cpu_masks("14,15,30,31", 2), ["14,15", "30,31"])
        self.assertEqual(cmp27.slice_cpu_masks("14-15,30-31", 1), ["14", "15", "30", "31"])
        with self.assertRaises(cmp27.CompareError):
            cmp27.slice_cpu_masks("0,1", 4)

    def test_b5_process_group_deadline_stops_before_cutoff_and_kills_grandchild(self):
        wd = os.path.join(self.td, "pg_test")
        os.makedirs(wd)
        pid_file = os.path.join(wd, "grandchild.pid")
        script = (
            "import os, subprocess, sys, time\n"
            "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
            f"open({pid_file!r}, 'w').write(str(p.pid))\n"
            "time.sleep(60)\n"
        )
        dl = cmp27.utc_now() + datetime.timedelta(seconds=0.8)
        res = cmp27.run_process_with_pg_cutoff(
            [sys.executable, "-c", script],
            cwd=wd,
            env=dict(os.environ, LC_ALL="C"),
            timeout_s=10.0,
            deadline_dt=dl,
            grace_s=0.1,
            reserve_s=0.45,
        )
        finished_utc = cmp27.utc_now()
        self.assertIs(res["timed_out"], True)
        self.assertIs(res["deadline_hit"], True)
        self.assertLess(finished_utc, dl, "process group must finish strictly BEFORE absolute deadline_dt")
        if os.path.isfile(pid_file):
            with open(pid_file, encoding="ascii") as pf:
                gcpid = int(pf.read().strip())
            time.sleep(0.05)
            alive = True
            try:
                os.kill(gcpid, 0)
            except ProcessLookupError:
                alive = False
            except PermissionError:
                alive = True
            self.assertIs(alive, False, f"orphan grandchild {gcpid} survived PG cutoff!")

    def test_b5_term_handler_exiting_rc0_still_fails(self):
        # A child catching SIGTERM and exiting 0 MUST STILL be rejected because timed_out=True!
        wd = os.path.join(self.td, "term_rc0")
        os.makedirs(wd)
        script = (
            "import signal, sys, time\n"
            "signal.signal(signal.SIGTERM, lambda s, f: sys.exit(0))\n"
            "time.sleep(30)\n"
        )
        dl = cmp27.utc_now() + datetime.timedelta(seconds=0.6)
        res = cmp27.run_process_with_pg_cutoff(
            [sys.executable, "-c", script],
            cwd=wd,
            env=dict(os.environ, LC_ALL="C"),
            timeout_s=10.0,
            deadline_dt=dl,
            grace_s=0.2,
            reserve_s=0.35,
        )
        self.assertEqual(res["rc"], 0)
        self.assertIs(res["timed_out"], True)
        self.assertIs(res["deadline_hit"], True)
        self.assertLess(cmp27.utc_now(), dl)

    def test_b3_tarball_symlink_rejected(self):
        bad_tar = os.path.join(self.td, "bad_sym.tar.gz")
        with tarfile.open(bad_tar, "w:gz") as tf:
            ti = tarfile.TarInfo("escape_link")
            ti.type = tarfile.SYMTYPE
            ti.linkname = "/etc/passwd"
            tf.addfile(ti)
        with self.assertRaises(cmp27.CompareError):
            cmp27.safe_extract_tar(bad_tar, os.path.join(self.td, "unpack_sym"))

    def test_b4_cap_overlap_path_escape_and_disk_accounting(self):
        # Reject --raw-gpu-max-bytes > 1 GiB
        pkg_dir = os.path.join(self.td, "pkg_cap")
        os.makedirs(pkg_dir)
        out_dir = os.path.join(self.td, "out_cap")
        with self.assertRaises(cmp27.CompareError):
            cmp27.main([
                "--pkg", pkg_dir, "--out", out_dir, "--phase", "score",
                "--raw-gpu-max-bytes", str(cmp27.HARD_RAW_GPU_MAX_BYTES + 1),
            ])

        # Reject --out overlapping --pkg (same, subdir, parent)
        with self.assertRaises(cmp27.CompareError):
            cmp27.main(["--pkg", pkg_dir, "--out", pkg_dir, "--phase", "score"])
        with self.assertRaises(cmp27.CompareError):
            cmp27.main(["--pkg", pkg_dir, "--out", os.path.join(pkg_dir, "sub"), "--phase", "score"])
        with self.assertRaises(cmp27.CompareError):
            cmp27.main(["--pkg", pkg_dir, "--out", self.td, "--phase", "score"])

        # Reject manifest path traversal (../escape)
        esc_pkg = os.path.join(self.td, "esc_pkg")
        os.makedirs(esc_pkg)
        ev.atomic_dump_json({"basins": [{"basin": "b1", "dir": "../pkg_cap"}]}, os.path.join(esc_pkg, "manifest.json"))
        with self.assertRaises(cmp27.CompareError):
            cmp27.discover_basins(esc_pkg)

        # On-disk accounting catches untracked files under raw_gpu/
        rg = os.path.join(self.td, "rg_disk")
        os.makedirs(os.path.join(rg, "b_prev", "no_dissurf"))
        with open(os.path.join(rg, "b_prev", "no_dissurf", "junk.mat"), "wb") as f:
            f.write(b"\x00" * 300)
        src_d = os.path.join(self.td, "src_d")
        os.makedirs(src_d)
        with open(os.path.join(src_d, "child.mat"), "wb") as f:
            f.write(b"\x00" * 300)
        with self.assertRaises(cmp27.CompareError):
            cmp27.commit_outputs_transactional(src_d, ["child.mat"], rg, "b_new", "no_dissurf", cap_bytes=500)
        self.assertFalse(os.path.exists(os.path.join(rg, "b_new", "no_dissurf")))

    def test_end_to_end_tar_gz_phase_split_lock_tmpdir_resume_and_tamper(self):
        pkg_stage = os.path.join(self.td, "pkg_stage")
        pkg_root = os.path.join(pkg_stage, "swan_gpu_27basins_1h_pkg")
        basins_dir = os.path.join(pkg_root, "basins")
        for bname in ("basin_a", "basin_b"):
            bd = os.path.join(basins_dir, bname)
            os.makedirs(bd)
            with open(os.path.join(bd, "bottom.bot"), "w", encoding="ascii") as f:
                f.write("10.0 10.0\n")
            with open(os.path.join(bd, "wind.dat"), "w", encoding="ascii") as f:
                f.write("5.0 270.0\n")
            with open(os.path.join(bd, "child_with_dissurf.swn"), "w", encoding="ascii") as f:
                f.write("$ with_dissurf\nBLOCK 'COMPGRID' NOHEAD 'child.mat' LAYOUT 3 DEPTH HSIGN RTP TM01 DIR DSPR QB DISSURF\n")
            with open(os.path.join(bd, "child_no_dissurf.swn"), "w", encoding="ascii") as f:
                f.write("$ no_dissurf\nBLOCK 'COMPGRID' NOHEAD 'child.mat' LAYOUT 3 DEPTH HSIGN RTP TM01 DIR DSPR QB\n")

        manifest = {
            "basins": [
                {"basin": "basin_a", "dir": "basins/basin_a", "spot_pins": [200]},
                {"basin": "basin_b", "dir": "basins/basin_b"},
            ]
        }
        ev.atomic_dump_json(manifest, os.path.join(pkg_root, "manifest.json"))

        sum_lines = []
        for rdir, _dirs, files in os.walk(pkg_root):
            for fn in sorted(files):
                fp = os.path.join(rdir, fn)
                rel = os.path.relpath(fp, pkg_root).replace(os.sep, "/")
                sum_lines.append(f"{ev.sha256_file(fp)}  {rel}")
        with open(os.path.join(pkg_root, "SHA256SUMS"), "w", encoding="utf-8") as f:
            f.write("\n".join(sorted(sum_lines)) + "\n")

        tar_path = os.path.join(self.td, "swan_gpu_27basins_1h_pkg.tar.gz")
        with tarfile.open(tar_path, "w:gz") as tf:
            tf.add(pkg_root, arcname="swan_gpu_27basins_1h_pkg")
        tar_sha_before = ev.sha256_file(tar_path)

        lock_path = os.path.join(self.td, "test_gpu.lock")
        # Mock GPU exe emitting REAL type="run" header + type="dispatch" swg_run.jsonl + matching PRINT witness!
        mock_gpu = os.path.join(self.td, "mock_swangpu.py")
        with open(mock_gpu, "w", encoding="utf-8") as f:
            f.write(
                f"#!{sys.executable}\n"
                "import fcntl, os, sys\n"
                f"sys.path.insert(0, {os.path.join(ROOT, 'scripts')!r})\n"
                "import compare_27basins_1h as c\n"
                "assert os.environ.get('SWG_BACKEND') == 'cuda'\n"
                "assert os.environ.get('SWG_FALLBACK') == 'none'\n"
                "assert os.environ.get('CUDA_DISABLE_PTX_JIT') == '1'\n"
                "assert os.environ.get('SWG_ADMIT') == 'implemented'\n"
                f"fd = os.open({lock_path!r}, os.O_RDONLY)\n"
                "try:\n"
                "    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
                "    raise SystemExit(91)\n"
                "except BlockingIOError:\n"
                "    pass\n"
                "finally:\n"
                "    os.close(fd)\n"
                "deck = open('INPUT', encoding='ascii').read()\n"
                "inc = 'DISSURF' in deck\n"
                "c.write_mat5('child.mat', c._make_sample_fields(include_ssurf=inc), header_text='GPU MAT HDR')\n"
                "open('PRINT', 'w').write(' SWG: solve backend=cuda reason=ok\\n accuracy OK in  99.20 % of wet grid points ( 98.00 % required)\\n')\n"
                "open('swg_run.jsonl', 'w').write(c.make_real_swg_jsonl())\n"
                "open('norm_end', 'w').write('')\n"
            )
        os.chmod(mock_gpu, 0o755)

        mock_cpu = os.path.join(self.td, "mock_nightly.py")
        with open(mock_cpu, "w", encoding="utf-8") as f:
            f.write(
                f"#!{sys.executable}\n"
                "import fcntl, os, stat, sys\n"
                f"sys.path.insert(0, {os.path.join(ROOT, 'scripts')!r})\n"
                "import compare_27basins_1h as c\n"
                "assert os.environ.get('OMP_NUM_THREADS') == '1'\n"
                "td = os.environ['TMPDIR']\n"
                "assert stat.S_IMODE(os.stat(td).st_mode) == 0o700\n"
                f"fd = os.open({lock_path!r}, os.O_RDONLY)\n"
                "try:\n"
                "    fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)\n"
                "    fcntl.flock(fd, fcntl.LOCK_UN)\n"
                "except BlockingIOError:\n"
                "    raise SystemExit(92)\n"
                "finally:\n"
                "    os.close(fd)\n"
                "deck = open('INPUT', encoding='ascii').read()\n"
                "inc = 'DISSURF' in deck\n"
                "c.write_mat5('child.mat', c._make_sample_fields(include_ssurf=inc), header_text='CPU MAT HDR')\n"
                "open('PRINT', 'w').write(' accuracy OK in  99.20 % of wet grid points ( 98.00 % required)\\n')\n"
                "open('norm_end', 'w').write('')\n"
            )
        os.chmod(mock_cpu, 0o755)

        out_dir = os.path.join(self.td, "out_run")
        # Run split phases (--phase gpu, then --phase cpu, then --phase score) to exercise resume binding!
        self.assertEqual(cmp27.main([
            "--pkg", tar_path, "--swangpu", mock_gpu, "--out", out_dir,
            "--phase", "gpu", "--gpu-lock", lock_path, "--admit-implemented", "--raw-gpu-max-bytes", "10485760",
        ]), 0)
        self.assertEqual(cmp27.main([
            "--pkg", tar_path, "--nightly-exe", mock_cpu, "--out", out_dir,
            "--phase", "cpu", "--cpus", "6,7", "--nightly-threads", "1", "--cpu-repeat-basins", "2",
        ]), 0)
        self.assertEqual(cmp27.main([
            "--pkg", tar_path, "--out", out_dir, "--phase", "score", "--raw-gpu-max-bytes", "10485760",
        ]), 0)

        self.assertEqual(ev.sha256_file(tar_path), tar_sha_before)
        self.assertFalse(os.path.exists(os.path.join(out_dir, "_pkg_tmp")))
        self.assertFalse(os.path.exists(os.path.join(out_dir, "_work")))
        self.assertFalse(os.path.exists(os.path.join(out_dir, "_mpi_tmp")))
        self.assertFalse(os.path.exists(os.path.join(out_dir, "_gpu_stage")))

        rep = ev.load_strict(os.path.join(out_dir, "report.json"))
        self.assertEqual(rep["summary"]["overall_verdict"], "PASS (bitgleich)")
        self.assertEqual(rep["summary"]["pass_bitgleich"], 2)
        self.assertIs(rep["summary"]["gpu_phase_ok"], True)
        self.assertIs(rep["summary"]["cpu_phase_ok"], True)
        self.assertEqual(rep["meta"]["pkg_sha256sums"]["checked"], 9)
        self.assertIs(rep["cpu_repeat"]["ran"], True)
        self.assertEqual(rep["cpu_repeat"]["completed"], 2)
        for bn in ("basin_a", "basin_b"):
            self.assertIs(rep["basins"][bn]["dissurf_invariance"]["pass"], True)
            self.assertIs(rep["cpu_repeat"]["basins"][bn]["with_dissurf"]["deterministic_0bit"], True)
            rg = os.path.join(out_dir, "raw_gpu", bn, "with_dissurf")
            self.assertFalse(os.path.exists(os.path.join(rg, "bottom.bot")))
            self.assertFalse(os.path.exists(os.path.join(rg, "wind.dat")))
            self.assertTrue(os.path.isfile(os.path.join(rg, "child.mat")))

        # B4 Resume binding: attempting --phase gpu with a DIFFERENT executable into same --out MUST FAIL!
        mock_gpu2 = os.path.join(self.td, "mock_swangpu_alt.py")
        shutil.copyfile(mock_gpu, mock_gpu2)
        with open(mock_gpu2, "a", encoding="utf-8") as f:
            f.write("# different sha256\n")
        os.chmod(mock_gpu2, 0o755)
        with self.assertRaises(cmp27.CompareError):
            cmp27.main([
                "--pkg", tar_path, "--swangpu", mock_gpu2, "--out", out_dir,
                "--phase", "gpu", "--gpu-lock", lock_path, "--admit-implemented",
            ])

        # B4 Tampering raw_gpu file on disk MUST be caught by --phase score!
        with open(os.path.join(out_dir, "raw_gpu", "basin_a", "with_dissurf", "PRINT"), "a", encoding="utf-8") as f:
            f.write("tamper\n")
        with self.assertRaises(cmp27.CompareError):
            cmp27.main(["--pkg", tar_path, "--out", out_dir, "--phase", "score"])

    def test_tampered_sha256sums_fails_closed(self):
        pkg_dir = os.path.join(self.td, "bad_pkg")
        bd = os.path.join(pkg_dir, "basins", "b1")
        os.makedirs(bd)
        with open(os.path.join(bd, "child_no_dissurf.swn"), "w", encoding="ascii") as f:
            f.write("$ deck\n")
        with open(os.path.join(pkg_dir, "SHA256SUMS"), "w", encoding="utf-8") as f:
            f.write(("a" * 64) + "  basins/b1/child_no_dissurf.swn\n")
        with self.assertRaises(cmp27.CompareError):
            cmp27.verify_pkg_sha256sums(pkg_dir)

    def test_cpu_repeat_skipped_under_180s_serial_diag_and_phase_fail_rc(self):
        pkg_dir = os.path.join(self.td, "pkg_diag")
        bd = os.path.join(pkg_dir, "basins", "b1")
        os.makedirs(bd)
        with open(os.path.join(bd, "child_with_dissurf.swn"), "w", encoding="ascii") as f:
            f.write("BLOCK 'COMPGRID' NOHEAD 'child.mat' LAYOUT 3 DEPTH HSIGN RTP TM01 DIR DSPR QB DISSURF\n")
        with open(os.path.join(bd, "child_no_dissurf.swn"), "w", encoding="ascii") as f:
            f.write("BLOCK 'COMPGRID' NOHEAD 'child.mat' LAYOUT 3 DEPTH HSIGN RTP TM01 DIR DSPR QB\n")

        lock_path = os.path.join(self.td, "diag_gpu.lock")
        one_ulp = cmp27.nextafter_f32(1.5 + 0.0005 * 200, 1)

        def _mk_mock(path, hs_val, is_gpu, fail_rc=False):
            with open(path, "w", encoding="utf-8") as f:
                f.write(
                    f"#!{sys.executable}\n"
                    "import sys\n"
                    f"sys.path.insert(0, {os.path.join(ROOT, 'scripts')!r})\n"
                    "import compare_27basins_1h as c\n"
                    "deck = open('INPUT', encoding='ascii').read()\n"
                    "inc = 'DISSURF' in deck\n"
                    f"c.write_mat5('child.mat', c._make_sample_fields(hs_override={{200: {hs_val!r}}}, include_ssurf=inc))\n"
                    f"open('PRINT', 'w').write({'\" SWG: solve backend=cuda reason=ok\\\\n accuracy OK in  99.10 % of wet grid points ( 98.00 % required)\\\\n\"' if is_gpu else '\" accuracy OK in  99.10 % of wet grid points ( 98.00 % required)\\\\n\"'})\n"
                    + ("open('swg_run.jsonl', 'w').write(c.make_real_swg_jsonl())\n" if is_gpu else "")
                    + "open('norm_end', 'w').write('')\n"
                    + ("sys.exit(7)\n" if fail_rc else "")
                )
            os.chmod(path, 0o755)

        mock_gpu = os.path.join(self.td, "m_gpu.py")
        mock_gpu_fail = os.path.join(self.td, "m_gpu_fail.py")
        mock_cpu = os.path.join(self.td, "m_cpu.py")
        mock_ser = os.path.join(self.td, "m_ser.py")
        _mk_mock(mock_gpu, 1.5 + 0.0005 * 200, True)
        _mk_mock(mock_gpu_fail, 1.5 + 0.0005 * 200, True, fail_rc=True)
        _mk_mock(mock_cpu, one_ulp, False)
        _mk_mock(mock_ser, 1.5 + 0.0005 * 200, False)

        # B2: Phase-only --phase gpu returns non-zero when GPU subprocess exits rc=7!
        out_fail = os.path.join(self.td, "out_gpu_fail")
        rc_fail = cmp27.main([
            "--pkg", pkg_dir, "--swangpu", mock_gpu_fail, "--out", out_fail,
            "--phase", "gpu", "--gpu-lock", lock_path,
        ])
        self.assertEqual(rc_fail, 1)

        tol_path = os.path.join(self.td, "custom_tol.json")
        # Tightening Hsig.abs (0.0015 <= registered 0.002) is allowed; relaxing is forbidden!
        ev.atomic_dump_json({"Hsig": {"abs": 0.0015}}, tol_path)

        # CPU deadline only 60s ahead -> main CPU runs complete, repeat (<180s) skipped cleanly!
        cpu_dl = cmp27.utc_iso(cmp27.utc_now() + datetime.timedelta(seconds=60))
        out_dir = os.path.join(self.td, "out_diag")
        rc = cmp27.main([
            "--pkg", pkg_dir,
            "--swangpu", mock_gpu,
            "--nightly-exe", mock_cpu,
            "--serial-exe", mock_ser,
            "--out", out_dir,
            "--phase", "all",
            "--cpus", "6,7",
            "--nightly-threads", "1",
            "--gpu-lock", lock_path,
            "--cpu-deadline-utc", cpu_dl,
            "--cpu-repeat-basins", "2",
            "--tolerances", tol_path,
        ])
        self.assertEqual(rc, 0)
        rep = ev.load_strict(os.path.join(out_dir, "report.json"))
        self.assertEqual(rep["summary"]["overall_verdict"], "PASS (in Toleranz)")
        self.assertEqual(rep["meta"]["tolerances"]["Hsig"]["abs"], 0.0015)
        self.assertIs(rep["cpu_repeat"]["ran"], False)
        self.assertIn("180s", rep["cpu_repeat"]["reason"])
        sd = rep["serial_diagnostic"]["b1"]["no_dissurf"]
        self.assertEqual(sd["gpu_vs_serial"]["child.mat"]["bit_diffs"], 0)
        self.assertEqual(sd["nightly_vs_serial"]["child.mat"]["bit_diffs"], 1)

    def test_b2_phase_gpu_and_cpu_reject_missing_mat_or_accuracy(self):
        pkg_dir = self._make_valid_pkg("pkg_b2_phase")
        lock_path = os.path.join(self.td, "b2_phase.lock")

        # Mock processes exiting rc=0 with norm_end & witness, but missing MAT AND missing accuracy
        gpu_nomat = self._make_mock_exe("gpu_nomat.py", True, write_mat=False, write_acc=False)
        cpu_nomat = self._make_mock_exe("cpu_nomat.py", False, write_mat=False, write_acc=False)
        out1 = os.path.join(self.td, "out_b2_nomat")
        rc_g = cmp27.main([
            "--pkg", pkg_dir, "--swangpu", gpu_nomat, "--out", out1,
            "--phase", "gpu", "--gpu-lock", lock_path,
        ])
        self.assertEqual(rc_g, 1)
        rep1 = ev.load_strict(os.path.join(out1, "report.json"))
        self.assertIs(rep1["summary"]["gpu_phase_ok"], False)
        self.assertTrue(rep1["summary"]["gpu_phase_errors"])

        rc_c = cmp27.main([
            "--pkg", pkg_dir, "--nightly-exe", cpu_nomat, "--out", out1,
            "--phase", "cpu", "--cpus", "6,7", "--nightly-threads", "1", "--cpu-repeat-basins", "0",
        ])
        self.assertEqual(rc_c, 1)
        rep1b = ev.load_strict(os.path.join(out1, "report.json"))
        self.assertIs(rep1b["summary"]["cpu_phase_ok"], False)
        self.assertTrue(rep1b["summary"]["cpu_phase_errors"])

        # Mock processes producing Hsig-only MAT (missing Depth and core fields) must ALSO fail in phase!
        gpu_hs = self._make_mock_exe("gpu_hsonly.py", True, write_mat=True, write_acc=True, hsig_only=True)
        cpu_hs = self._make_mock_exe("cpu_hsonly.py", False, write_mat=True, write_acc=True, hsig_only=True)
        out2 = os.path.join(self.td, "out_b2_hsonly")
        self.assertEqual(cmp27.main([
            "--pkg", pkg_dir, "--swangpu", gpu_hs, "--out", out2,
            "--phase", "gpu", "--gpu-lock", lock_path,
        ]), 1)
        self.assertEqual(cmp27.main([
            "--pkg", pkg_dir, "--nightly-exe", cpu_hs, "--out", out2,
            "--phase", "cpu", "--cpus", "6,7", "--nightly-threads", "1", "--cpu-repeat-basins", "0",
        ]), 1)

    def test_b2_score_rejects_empty_mode_records(self):
        pkg_dir = self._make_valid_pkg("pkg_b2_emptyrec")
        lock_path = os.path.join(self.td, "b2_emptyrec.lock")
        m_gpu = self._make_mock_exe("m_gpu_er.py", True)
        m_cpu = self._make_mock_exe("m_cpu_er.py", False)
        out_dir = os.path.join(self.td, "out_b2_er")
        self.assertEqual(cmp27.main([
            "--pkg", pkg_dir, "--swangpu", m_gpu, "--out", out_dir,
            "--phase", "gpu", "--gpu-lock", lock_path,
        ]), 0)
        self.assertEqual(cmp27.main([
            "--pkg", pkg_dir, "--nightly-exe", m_cpu, "--out", out_dir,
            "--phase", "cpu", "--cpus", "6,7", "--nightly-threads", "1", "--cpu-repeat-basins", "0",
        ]), 0)

        # Clear GPU per-mode record to empty {} -> --phase score MUST return 1 (FAIL)!
        rpath = os.path.join(out_dir, "report.json")
        orig_rep = ev.load_strict(rpath)
        bad_g = ev.load_strict(rpath)
        bad_g["basins"]["b1"]["gpu"]["with_dissurf"] = {}
        ev.atomic_dump_json(bad_g, rpath, indent=2)
        self.assertEqual(cmp27.main(["--pkg", pkg_dir, "--out", out_dir, "--phase", "score"]), 1)

        # Clear CPU per-mode record to empty {} -> --phase score MUST return 1 (FAIL)!
        bad_c = dict(orig_rep)
        bad_c["basins"] = {
            "b1": {
                "gpu": dict(orig_rep["basins"]["b1"]["gpu"]),
                "cpu": {**orig_rep["basins"]["b1"]["cpu"], "no_dissurf": {}},
                "modes": {},
            }
        }
        ev.atomic_dump_json(bad_c, rpath, indent=2)
        self.assertEqual(cmp27.main(["--pkg", pkg_dir, "--out", out_dir, "--phase", "score"]), 1)

        # Restoring valid records passes score cleanly!
        ev.atomic_dump_json(orig_rep, rpath, indent=2)
        self.assertEqual(cmp27.main(["--pkg", pkg_dir, "--out", out_dir, "--phase", "score"]), 0)

    def test_b2_inviolable_override_floor(self):
        # Attempting to drop Depth/core fields via override JSON MUST raise CompareError
        with self.assertRaises(cmp27.CompareError):
            cmp27.deep_merge_tolerances(
                cmp27.DEFAULT_TOLERANCES,
                {"required_fields": {"no_dissurf": ["Hsig"], "default": ["Hsig"]}},
            )
        # Attempting to drop Ssurf from with_dissurf MUST raise CompareError
        with self.assertRaises(cmp27.CompareError):
            cmp27.deep_merge_tolerances(
                cmp27.DEFAULT_TOLERANCES,
                {"required_fields": {"with_dissurf": list(cmp27.SEVEN_CORE_FIELDS)}},
            )
        # Attempting to disable require_accuracy MUST raise CompareError
        with self.assertRaises(cmp27.CompareError):
            cmp27.deep_merge_tolerances(
                cmp27.DEFAULT_TOLERANCES,
                {"preconditions": {"require_accuracy": 0}},
            )
        # CLI --tolerances-json alias rejects floor violation with non-zero CompareError
        pkg_dir = self._make_valid_pkg("pkg_b2_floor")
        bad_tol = os.path.join(self.td, "bad_tol.json")
        ev.atomic_dump_json({"preconditions": {"require_accuracy": 0}}, bad_tol)
        with self.assertRaises(cmp27.CompareError):
            cmp27.main([
                "--pkg", pkg_dir, "--out", os.path.join(self.td, "out_floor"),
                "--phase", "score", "--tolerances-json", bad_tol,
            ])
        # Superset adding extra fields IS permitted
        ok_tol = cmp27.deep_merge_tolerances(
            cmp27.DEFAULT_TOLERANCES,
            {"required_fields": {"with_dissurf": list(cmp27.ALL_KNOWN_FIELDS) + ["Xp"]}},
        )
        self.assertIn("Xp", ok_tol["required_fields"]["with_dissurf"])
        # Defense-in-depth: direct evaluate_mat_pair with mutated tol and Hsig-only MATs still FAILS
        p_hs = os.path.join(self.td, "hs_direct.mat")
        cmp27.write_mat5(p_hs, [("Hsig", 2, 2, [1.0, 1.1, 1.2, 1.3])])
        mut_tol = cmp27.deep_merge_tolerances(cmp27.DEFAULT_TOLERANCES, None)
        mut_tol["preconditions"]["require_accuracy"] = 0
        dg = cmp27._clean_diag(True)
        dc = cmp27._clean_diag(False)
        dg["accuracy_pct"] = None
        dc["accuracy_pct"] = None
        res = cmp27.evaluate_mat_pair(p_hs, p_hs, dg, dc, mut_tol, required_fields=["Hsig"], mode="with_dissurf")
        self.assertEqual(res["verdict"], "FAIL")
        self.assertIs(res["preconditions"]["accuracy_ok"], False)
        self.assertIs(res["preconditions"]["depth_ok"], False)

    def test_b2_distinct_dissurf_decks_required(self):
        # 1. Both modes mapped to the exact same .swn path in manifest.json -> CompareError
        pkg1 = os.path.join(self.td, "pkg_same_deck")
        bd1 = os.path.join(pkg1, "basins", "b1")
        os.makedirs(bd1)
        with open(os.path.join(bd1, "child_with_dissurf.swn"), "w", encoding="ascii") as f:
            f.write("BLOCK 'COMPGRID' NOHEAD 'child.mat' LAYOUT 3 DEPTH HSIGN RTP TM01 DIR DSPR QB DISSURF\n")
        ev.atomic_dump_json(
            {"basins": [{"basin": "b1", "dir": "basins/b1",
                         "decks": {"with_dissurf": "child_with_dissurf.swn", "no_dissurf": "child_with_dissurf.swn"}}]},
            os.path.join(pkg1, "manifest.json"),
        )
        with self.assertRaises(cmp27.CompareError):
            cmp27.discover_basins(pkg1)

        # 2. Two different filenames with identical content -> CompareError
        pkg2 = os.path.join(self.td, "pkg_dup_content")
        bd2 = os.path.join(pkg2, "basins", "b1")
        os.makedirs(bd2)
        same_txt = "BLOCK 'COMPGRID' NOHEAD 'child.mat' LAYOUT 3 DEPTH HSIGN RTP TM01 DIR DSPR QB DISSURF\n"
        with open(os.path.join(bd2, "child_with_dissurf.swn"), "w", encoding="ascii") as f:
            f.write(same_txt)
        with open(os.path.join(bd2, "child_no_dissurf.swn"), "w", encoding="ascii") as f:
            f.write(same_txt)
        with self.assertRaises(cmp27.CompareError):
            cmp27.discover_basins(pkg2)

        # 3. Distinct files but mismatched base output requests (extra WIND in with_dissurf) -> CompareError
        pkg3 = os.path.join(self.td, "pkg_mismatch_req")
        bd3 = os.path.join(pkg3, "basins", "b1")
        os.makedirs(bd3)
        with open(os.path.join(bd3, "child_with_dissurf.swn"), "w", encoding="ascii") as f:
            f.write("BLOCK 'COMPGRID' NOHEAD 'child.mat' LAYOUT 3 DEPTH HSIGN RTP TM01 DIR DSPR QB WIND DISSURF\n")
        with open(os.path.join(bd3, "child_no_dissurf.swn"), "w", encoding="ascii") as f:
            f.write("BLOCK 'COMPGRID' NOHEAD 'child.mat' LAYOUT 3 DEPTH HSIGN RTP TM01 DIR DSPR QB\n")
        with self.assertRaises(cmp27.CompareError):
            cmp27.discover_basins(pkg3)

    def test_b4_removed_cpu_or_gpu_manifest_and_tamper_fail(self):
        pkg_dir = self._make_valid_pkg("pkg_b4_man")
        lock_path = os.path.join(self.td, "b4_man.lock")
        m_gpu = self._make_mock_exe("m_gpu_man.py", True)
        m_cpu = self._make_mock_exe("m_cpu_man.py", False)
        out_dir = os.path.join(self.td, "out_b4_man")
        self.assertEqual(cmp27.main([
            "--pkg", pkg_dir, "--swangpu", m_gpu, "--out", out_dir,
            "--phase", "gpu", "--gpu-lock", lock_path,
        ]), 0)
        self.assertEqual(cmp27.main([
            "--pkg", pkg_dir, "--nightly-exe", m_cpu, "--out", out_dir,
            "--phase", "cpu", "--cpus", "6,7", "--nightly-threads", "1", "--cpu-repeat-basins", "0",
        ]), 0)

        cpu_man = os.path.join(out_dir, "raw_cpu_sha256.json")
        gpu_man = os.path.join(out_dir, "raw_gpu_sha256.json")
        cpu_man_bak = os.path.join(self.td, "raw_cpu_sha256.bak")
        gpu_man_bak = os.path.join(self.td, "raw_gpu_sha256.bak")
        shutil.copyfile(cpu_man, cpu_man_bak)
        shutil.copyfile(gpu_man, gpu_man_bak)

        # Remove CPU manifest (even after tampering CPU PRINT!) -> --phase score MUST FAIL (CompareError)!
        os.unlink(cpu_man)
        with self.assertRaises(cmp27.CompareError):
            cmp27.main(["--pkg", pkg_dir, "--out", out_dir, "--phase", "score"])
        shutil.copyfile(cpu_man_bak, cpu_man)

        # Remove GPU manifest -> --phase score MUST FAIL (CompareError)!
        os.unlink(gpu_man)
        with self.assertRaises(cmp27.CompareError):
            cmp27.main(["--pkg", pkg_dir, "--out", out_dir, "--phase", "score"])
        shutil.copyfile(gpu_man_bak, gpu_man)

        # Alter CPU PRINT AND re-forge raw_cpu_sha256.json -> still caught by manifest SHA-256 phase binding!
        c_print = os.path.join(out_dir, "raw_cpu", "b1", "no_dissurf", "PRINT")
        with open(c_print, "a", encoding="utf-8") as f:
            f.write(" forged\n")
        rep = ev.load_strict(os.path.join(out_dir, "report.json"))
        cmp27.write_retained_manifest(
            os.path.join(out_dir, "raw_cpu"), cpu_man, "swg.raw_cpu_sha256.v2",
            identity_binding=cmp27._cpu_manifest_identity(rep["identity"]),
        )
        with self.assertRaises(cmp27.CompareError):
            cmp27.main(["--pkg", pkg_dir, "--out", out_dir, "--phase", "score"])

    def test_b4_symlink_output_subtree_into_pkg_refused(self):
        pkg_dir = self._make_valid_pkg("pkg_b4_sym")
        pkg_before = cmp27.compute_pkg_fingerprint(pkg_dir, pkg_dir)
        lock_path = os.path.join(self.td, "b4_sym.lock")
        m_gpu = self._make_mock_exe("m_gpu_sym.py", True)
        m_cpu = self._make_mock_exe("m_cpu_sym.py", False)

        # Pre-existing out/raw_cpu -> pkg_dir symlink MUST be refused with ZERO writes into pkg_dir!
        out_sym1 = os.path.join(self.td, "out_sym_cpu")
        os.makedirs(out_sym1)
        os.symlink(pkg_dir, os.path.join(out_sym1, "raw_cpu"))
        with self.assertRaises(cmp27.CompareError):
            cmp27.main([
                "--pkg", pkg_dir, "--nightly-exe", m_cpu, "--out", out_sym1,
                "--phase", "cpu", "--cpus", "6,7", "--nightly-threads", "1", "--cpu-repeat-basins", "0",
            ])
        self.assertEqual(cmp27.compute_pkg_fingerprint(pkg_dir, pkg_dir), pkg_before)

        # Nested symlink out/raw_cpu/b1 -> pkg_dir MUST ALSO be refused!
        out_sym2 = os.path.join(self.td, "out_sym_nested")
        os.makedirs(os.path.join(out_sym2, "raw_cpu"))
        os.symlink(pkg_dir, os.path.join(out_sym2, "raw_cpu", "b1"))
        with self.assertRaises(cmp27.CompareError):
            cmp27.main([
                "--pkg", pkg_dir, "--nightly-exe", m_cpu, "--out", out_sym2,
                "--phase", "cpu", "--cpus", "6,7", "--nightly-threads", "1", "--cpu-repeat-basins", "0",
            ])
        self.assertEqual(cmp27.compute_pkg_fingerprint(pkg_dir, pkg_dir), pkg_before)

        # Pre-existing out/raw_gpu -> pkg_dir symlink MUST be refused!
        out_sym3 = os.path.join(self.td, "out_sym_gpu")
        os.makedirs(out_sym3)
        os.symlink(pkg_dir, os.path.join(out_sym3, "raw_gpu"))
        with self.assertRaises(cmp27.CompareError):
            cmp27.main([
                "--pkg", pkg_dir, "--swangpu", m_gpu, "--out", out_sym3,
                "--phase", "gpu", "--gpu-lock", lock_path,
            ])
        self.assertEqual(cmp27.compute_pkg_fingerprint(pkg_dir, pkg_dir), pkg_before)

    def test_b4_hidden_over_1gib_and_swap_leftover_caught(self):
        pkg_dir = self._make_valid_pkg("pkg_b4_hid")
        lock_path = os.path.join(self.td, "b4_hid.lock")
        m_gpu = self._make_mock_exe("m_gpu_hid.py", True)
        m_cpu = self._make_mock_exe("m_cpu_hid.py", False)
        out_dir = os.path.join(self.td, "out_b4_hid")
        self.assertEqual(cmp27.main([
            "--pkg", pkg_dir, "--swangpu", m_gpu, "--out", out_dir,
            "--phase", "gpu", "--gpu-lock", lock_path,
        ]), 0)
        self.assertEqual(cmp27.main([
            "--pkg", pkg_dir, "--nightly-exe", m_cpu, "--out", out_dir,
            "--phase", "cpu", "--cpus", "6,7", "--nightly-threads", "1", "--cpu-repeat-basins", "0",
        ]), 0)

        # Place sparse 1,073,741,825-byte hidden file under raw_gpu/ (0 disk blocks, st_size = 1 GiB + 1!)
        hid_path = os.path.join(out_dir, "raw_gpu", ".hidden_over_1gib")
        with open(hid_path, "wb") as f:
            f.truncate(cmp27.HARD_RAW_GPU_MAX_BYTES + 1)
        # Caught immediately by --phase score AND by --phase gpu!
        with self.assertRaises(cmp27.CompareError) as cm_s:
            cmp27.main(["--pkg", pkg_dir, "--out", out_dir, "--phase", "score"])
        self.assertIn("cap", str(cm_s.exception).lower())
        with self.assertRaises(cmp27.CompareError) as cm_g:
            cmp27.main([
                "--pkg", pkg_dir, "--swangpu", m_gpu, "--out", out_dir,
                "--phase", "gpu", "--gpu-lock", lock_path,
            ])
        self.assertIn("cap", str(cm_g.exception).lower())
        os.unlink(hid_path)

        # Small leftover swap dir under raw_gpu/b1/.no_dissurf.tmp.99999.1/ is ALSO counted & caught!
        swap_dir = os.path.join(out_dir, "raw_gpu", "b1", ".no_dissurf.tmp.99999.1")
        os.makedirs(swap_dir)
        with open(os.path.join(swap_dir, "leftover.mat"), "wb") as f:
            f.write(b"\x00" * 64)
        with self.assertRaises(cmp27.CompareError):
            cmp27.main(["--pkg", pkg_dir, "--out", out_dir, "--phase", "score"])
        shutil.rmtree(swap_dir)
        self.assertEqual(cmp27.main(["--pkg", pkg_dir, "--out", out_dir, "--phase", "score"]), 0)

    def test_b5_expired_deadline_never_acquires_idle_flock(self):
        lock_path = os.path.join(self.td, "b5_idle_exp.lock")
        past_dl = cmp27.utc_now() - datetime.timedelta(seconds=5)

        flock_calls = []
        orig_flock = fcntl.flock

        def _spy_flock(fd, op):
            flock_calls.append(op)
            return orig_flock(fd, op)

        with mock.patch.object(cmp27.fcntl, "flock", side_effect=_spy_flock):
            # Direct FileFlock on idle lock with expired deadline -> refused with 0 flock calls!
            with self.assertRaises(cmp27.CompareError):
                with cmp27.FileFlock(lock_path, deadline_dt=past_dl):
                    pass
            self.assertEqual(flock_calls, [])

            # Full --phase gpu on idle lock with expired deadline -> rc==1 with 0 flock calls!
            pkg_dir = self._make_valid_pkg("pkg_b5_exp")
            m_gpu = self._make_mock_exe("m_gpu_b5_exp.py", True)
            out_dir = os.path.join(self.td, "out_b5_exp")
            rc = cmp27.main([
                "--pkg", pkg_dir, "--swangpu", m_gpu, "--out", out_dir,
                "--phase", "gpu", "--gpu-lock", lock_path,
                "--gpu-deadline-utc", cmp27.utc_iso(past_dl),
            ])
            self.assertEqual(rc, 1)
            self.assertEqual(flock_calls, [])
            rep = ev.load_strict(os.path.join(out_dir, "report.json"))
            self.assertIsNone(rep["meta"]["gpu_lock_acquired_utc"])
            self.assertIs(rep["summary"]["gpu_phase_ok"], False)

    def test_b5_staging_latency_outside_gpu_flock_and_release_before_cutoff(self):
        pkg_dir = self._make_valid_pkg("pkg_b5_stage")
        lock_path = os.path.join(self.td, "b5_stage.lock")
        orig_stage = cmp27.stage_isolated_workdir
        orig_save = cmp27.save_report_atomic
        orig_flock = fcntl.flock

        # Probe A: slow staging consumes deadline reserve BEFORE lock -> lock is NEVER acquired!
        flock_calls_a = []

        def _slow_stage_a(*a, **kw):
            time.sleep(0.35)
            return orig_stage(*a, **kw)

        def _spy_flock_a(fd, op):
            flock_calls_a.append(op)
            return orig_flock(fd, op)

        m_gpu_fast = self._make_mock_exe("m_gpu_fast_b5.py", True)
        out_a = os.path.join(self.td, "out_b5_probe_a")
        with mock.patch.object(cmp27, "DEADLINE_RESERVE_S", 0.4), \
             mock.patch.object(cmp27, "stage_isolated_workdir", side_effect=_slow_stage_a), \
             mock.patch.object(cmp27.fcntl, "flock", side_effect=_spy_flock_a):
            dl_a = cmp27.utc_now() + datetime.timedelta(seconds=0.65)
            rc_a = cmp27.main([
                "--pkg", pkg_dir, "--swangpu", m_gpu_fast, "--out", out_a,
                "--phase", "gpu", "--gpu-lock", lock_path,
                "--gpu-deadline-utc", dl_a.isoformat(),
            ])
        self.assertEqual(rc_a, 1)
        self.assertEqual(flock_calls_a, [], "GPU flock must NOT be acquired when pre-staging exhausts reserve")

        # Probe B: staging + commit + report writes all happen OUTSIDE GPU flock; flock releases strictly BEFORE cutoff!
        events = []
        lock_held = [False]
        release_utc = [None]

        def _tracked_stage(*a, **kw):
            events.append(("stage", lock_held[0]))
            time.sleep(0.1)
            return orig_stage(*a, **kw)

        def _tracked_save(*a, **kw):
            events.append(("save_report", lock_held[0]))
            return orig_save(*a, **kw)

        def _tracked_flock(fd, op):
            r = orig_flock(fd, op)
            if op & fcntl.LOCK_EX:
                lock_held[0] = True
                events.append(("lock_acq", True))
            elif op & fcntl.LOCK_UN:
                lock_held[0] = False
                release_utc[0] = cmp27.utc_now()
                events.append(("lock_rel", False))
            return r

        m_gpu_slow = self._make_mock_exe("m_gpu_slow_b5.py", True, sleep_s=10.0)
        out_b = os.path.join(self.td, "out_b5_probe_b")
        with mock.patch.object(cmp27, "DEADLINE_RESERVE_S", 0.6), \
             mock.patch.object(cmp27, "stage_isolated_workdir", side_effect=_tracked_stage), \
             mock.patch.object(cmp27, "save_report_atomic", side_effect=_tracked_save), \
             mock.patch.object(cmp27.fcntl, "flock", side_effect=_tracked_flock):
            dl_b = cmp27.utc_now() + datetime.timedelta(seconds=1.3)
            rc_b = cmp27.main([
                "--pkg", pkg_dir, "--swangpu", m_gpu_slow, "--out", out_b,
                "--phase", "gpu", "--gpu-lock", lock_path,
                "--gpu-deadline-utc", dl_b.isoformat(),
            ])
        self.assertEqual(rc_b, 1)
        self.assertIsNotNone(release_utc[0])
        self.assertLess(release_utc[0], dl_b, "GPU flock must be released STRICTLY BEFORE absolute deadline")
        self.assertFalse(any(held for name, held in events if name == "stage"), f"staging occurred under GPU flock: {events}")
        self.assertFalse(any(held for name, held in events if name == "save_report"), f"report write occurred under GPU flock: {events}")

    def test_b2_score_rejects_stripped_record_missing_phase_ok(self):
        pkg_dir = self._make_valid_pkg("pkg_b2_strip")
        lock_path = os.path.join(self.td, "b2_strip.lock")
        m_gpu = self._make_mock_exe("m_gpu_strip.py", True)
        m_cpu = self._make_mock_exe("m_cpu_strip.py", False)
        out_dir = os.path.join(self.td, "out_b2_strip")
        self.assertEqual(cmp27.main([
            "--pkg", pkg_dir, "--swangpu", m_gpu, "--out", out_dir,
            "--phase", "gpu", "--gpu-lock", lock_path,
        ]), 0)
        self.assertEqual(cmp27.main([
            "--pkg", pkg_dir, "--nightly-exe", m_cpu, "--out", out_dir,
            "--phase", "cpu", "--cpus", "6,7", "--nightly-threads", "1", "--cpu-repeat-basins", "0",
        ]), 0)

        rpath = os.path.join(out_dir, "report.json")
        orig_rep = ev.load_strict(rpath)

        # Pass-3 critic exact probe: stripped record missing phase_ok, accuracy_pct, MATs, GPU witness
        stripped = {
            "rc": 0, "timed_out": False, "deadline_hit": False, "wall_s": 0.0,
            "kept_files": ["PRINT"], "diag": {"norm_end": True},
        }
        bad1 = ev.load_strict(rpath)
        bad1["basins"]["b1"]["gpu"]["with_dissurf"] = dict(stripped)
        ev.atomic_dump_json(bad1, rpath, indent=2)
        self.assertEqual(cmp27.main(["--pkg", pkg_dir, "--out", out_dir, "--phase", "score"]), 1)

        # Stripping ONLY phase_ok while keeping everything else MUST STILL fail!
        bad2 = ev.load_strict(rpath)
        bad2["basins"]["b1"]["gpu"]["with_dissurf"] = dict(orig_rep["basins"]["b1"]["gpu"]["with_dissurf"])
        bad2["basins"]["b1"]["gpu"]["with_dissurf"].pop("phase_ok", None)
        ev.atomic_dump_json(bad2, rpath, indent=2)
        self.assertEqual(cmp27.main(["--pkg", pkg_dir, "--out", out_dir, "--phase", "score"]), 1)

        # Restoring full record passes cleanly
        ev.atomic_dump_json(orig_rep, rpath, indent=2)
        self.assertEqual(cmp27.main(["--pkg", pkg_dir, "--out", out_dir, "--phase", "score"]), 0)

    def test_b2_deck_second_mat_omitted_by_manifest_fails_all_phases(self):
        pkg_dir = os.path.join(self.td, "pkg_second_mat")
        bd = os.path.join(pkg_dir, "basins", "b1")
        os.makedirs(bd)
        with open(os.path.join(bd, "child_with_dissurf.swn"), "w", encoding="ascii") as f:
            f.write(
                "BLOCK 'COMPGRID' NOHEAD 'child.mat' LAYOUT 3 DEPTH HSIGN RTP TM01 DIR DSPR QB DISSURF\n"
                "BLOCK 'COMPGRID' NOHEAD 'second.mat' LAYOUT 3 DEPTH HSIGN RTP TM01 DIR DSPR QB DISSURF\n"
            )
        with open(os.path.join(bd, "child_no_dissurf.swn"), "w", encoding="ascii") as f:
            f.write(
                "BLOCK 'COMPGRID' NOHEAD 'child.mat' LAYOUT 3 DEPTH HSIGN RTP TM01 DIR DSPR QB\n"
                "BLOCK 'COMPGRID' NOHEAD 'second.mat' LAYOUT 3 DEPTH HSIGN RTP TM01 DIR DSPR QB\n"
            )
        # Manifest intentionally omits 'second.mat'!
        ev.atomic_dump_json(
            {"basins": [{"basin": "b1", "dir": "basins/b1", "expected_outputs": ["child.mat"]}]},
            os.path.join(pkg_dir, "manifest.json"),
        )
        basins = cmp27.discover_basins(pkg_dir)
        self.assertIn("second.mat", basins[0]["expected_mats"]["with_dissurf"])
        self.assertIn("second.mat", basins[0]["expected_mats"]["no_dissurf"])

        lock_path = os.path.join(self.td, "second_mat.lock")
        m_gpu = self._make_mock_exe("m_gpu_s2m.py", True)  # only writes child.mat!
        m_cpu = self._make_mock_exe("m_cpu_s2m.py", False)  # only writes child.mat!
        out_dir = os.path.join(self.td, "out_second_mat")
        self.assertEqual(cmp27.main([
            "--pkg", pkg_dir, "--swangpu", m_gpu, "--out", out_dir,
            "--phase", "gpu", "--gpu-lock", lock_path,
        ]), 1)
        self.assertEqual(cmp27.main([
            "--pkg", pkg_dir, "--nightly-exe", m_cpu, "--out", out_dir,
            "--phase", "cpu", "--cpus", "6,7", "--nightly-threads", "1", "--cpu-repeat-basins", "0",
        ]), 1)
        self.assertEqual(cmp27.main(["--pkg", pkg_dir, "--out", out_dir, "--phase", "score"]), 1)

    def test_b2_paired_block_frame_layout_schedule_must_match(self):
        cases = [
            (
                "diff_frame",
                "BLOCK 'COMPGRID' NOHEAD 'child.mat' LAYOUT 3 DEPTH HSIGN RTP TM01 DIR DSPR QB DISSURF\n",
                "BLOCK 'SUBGRID' NOHEAD 'child.mat' LAYOUT 3 DEPTH HSIGN RTP TM01 DIR DSPR QB\n",
            ),
            (
                "diff_header",
                "BLOCK 'COMPGRID' NOHEAD 'child.mat' LAYOUT 3 DEPTH HSIGN RTP TM01 DIR DSPR QB DISSURF\n",
                "BLOCK 'COMPGRID' HEAD 'child.mat' LAYOUT 3 DEPTH HSIGN RTP TM01 DIR DSPR QB\n",
            ),
            (
                "diff_layout",
                "BLOCK 'COMPGRID' NOHEAD 'child.mat' LAYOUT 3 DEPTH HSIGN RTP TM01 DIR DSPR QB DISSURF\n",
                "BLOCK 'COMPGRID' NOHEAD 'child.mat' LAYOUT 4 DEPTH HSIGN RTP TM01 DIR DSPR QB\n",
            ),
            (
                "diff_schedule",
                "BLOCK 'COMPGRID' NOHEAD 'child.mat' LAYOUT 3 DEPTH HSIGN RTP TM01 DIR DSPR QB DISSURF OUTPUT 20261209.000000 1 HR\n",
                "BLOCK 'COMPGRID' NOHEAD 'child.mat' LAYOUT 3 DEPTH HSIGN RTP TM01 DIR DSPR QB OUTPUT 20261209.000000 2 HR\n",
            ),
        ]
        for label, w_txt, n_txt in cases:
            pdir = os.path.join(self.td, f"pkg_{label}")
            bd = os.path.join(pdir, "basins", "b1")
            os.makedirs(bd)
            with open(os.path.join(bd, "child_with_dissurf.swn"), "w", encoding="ascii") as f:
                f.write(w_txt)
            with open(os.path.join(bd, "child_no_dissurf.swn"), "w", encoding="ascii") as f:
                f.write(n_txt)
            with self.assertRaises(cmp27.CompareError, msg=f"case {label} should fail"):
                cmp27.discover_basins(pdir)

    def test_b2_tighten_only_override_rejects_relaxation(self):
        # Relaxing ANY registered §2/§3 bound OR changing ANY immutable mask/domain selector MUST be rejected!
        for bad_ov in (
            {"preconditions": {"accuracy_min_pct": 97.0}},
            {"preconditions": {"accuracy_max_delta_pp": 0.5}},
            {"preconditions": {"depth_max_abs_m": 1.0e-3}},
            {"Hsig": {"abs": 0.003}},
            {"Hsig": {"abs": math.nextafter(0.002, math.inf)}},  # 1-ULP ceiling increase!
            {"Hsig": {"min_frac": 0.99}},
            {"Hsig": {"min_frac": math.nextafter(0.999, -math.inf)}},  # 1-ULP fraction-floor decrease!
            {"Dir": {"cap_deg": 3.0}},
            {"energy_mask": {"threshold_m": 0.0008}},  # immutable mask selector (lowered!)
            {"energy_mask": {"threshold_m": 0.0012}},  # immutable mask selector (raised!)
            {"RTpeak": {"e05_hs_min_m": 0.01}},  # immutable E05 selector (lowered!)
            {"RTpeak": {"e05_hs_min_m": 0.06}},  # immutable E05 selector (raised!)
            {"Qb": {"edge_level": 0.09}},  # immutable Qb selector
            {"Ssurf": {"wet_min_raw": -1.0e-4}},  # immutable dissurf neg selector
            {"Ssurf": {"wet_min_raw": -1.0e-7}},  # immutable dissurf neg selector (both directions!)
            {"Ssurf": {"sum_max_rel": 0.01}},
        ):
            with self.assertRaises(cmp27.CompareError, msg=f"override {bad_ov!r} must fail"):
                cmp27.deep_merge_tolerances(cmp27.DEFAULT_TOLERANCES, bad_ov)

        # CLI --tolerances rejecting accuracy_min_pct=97.0, energy_mask=0.0008, e05=0.01, and 1-ULP Hsig relaxation
        pkg_dir = self._make_valid_pkg("pkg_b2_relax")
        for idx, ov in enumerate((
            {"preconditions": {"accuracy_min_pct": 97.0}},
            {"energy_mask": {"threshold_m": 0.0008}},
            {"RTpeak": {"e05_hs_min_m": 0.01}},
            {"Hsig": {"abs": math.nextafter(0.002, math.inf)}},
            {"Hsig": {"min_frac": math.nextafter(0.999, -math.inf)}},
        )):
            bad_tol_p = os.path.join(self.td, f"relax_{idx}.json")
            ev.atomic_dump_json(ov, bad_tol_p)
            with self.assertRaises(cmp27.CompareError, msg=f"CLI override {ov!r} must fail"):
                cmp27.main([
                    "--pkg", pkg_dir, "--out", os.path.join(self.td, f"out_relax_{idx}"),
                    "--phase", "score", "--tolerances", bad_tol_p,
                ])

        # Defense-in-depth in evaluate_mat_pair: mutated accuracy_min_pct=97.0, energy_mask=0.0008, or 1-ULP Hsig STILL FAIL!
        p_mat = os.path.join(self.td, "acc_ref.mat")
        cmp27.write_mat5(p_mat, cmp27._make_sample_fields())
        for mut_fn in (
            lambda t: t["preconditions"].__setitem__("accuracy_min_pct", 97.0),
            lambda t: t["energy_mask"].__setitem__("threshold_m", 0.0008),
            lambda t: t["RTpeak"].__setitem__("e05_hs_min_m", 0.01),
            lambda t: t["Hsig"].__setitem__("abs", math.nextafter(0.002, math.inf)),
            lambda t: t["Hsig"].__setitem__("min_frac", math.nextafter(0.999, -math.inf)),
        ):
            mut_tol = cmp27.deep_merge_tolerances(cmp27.DEFAULT_TOLERANCES, None)
            mut_fn(mut_tol)
            dg = cmp27._clean_diag(True)
            dc = cmp27._clean_diag(False)
            dg["accuracy_pct"] = 97.9
            dc["accuracy_pct"] = 98.0
            r = cmp27.evaluate_mat_pair(p_mat, p_mat, dg, dc, mut_tol, mode="with_dissurf")
            self.assertEqual(r["verdict"], "FAIL")

        # Monotonic accuracy tightening: raising accuracy_min_pct to 99.0 with CPU=98.05 / GPU=97.90 MUST STILL FAIL!
        tight = cmp27.deep_merge_tolerances(
            cmp27.DEFAULT_TOLERANCES,
            {
                "preconditions": {"accuracy_min_pct": 99.0, "accuracy_max_delta_pp": 0.1},
                "Hsig": {"abs": 0.001, "min_frac": 0.9995},
                "Ssurf": {"abs": 0.02, "sum_max_rel": 0.001},
            },
        )
        self.assertEqual(tight["preconditions"]["accuracy_min_pct"], 99.0)
        self.assertEqual(tight["Hsig"]["abs"], 0.001)
        dg_m = cmp27._clean_diag(True)
        dc_m = cmp27._clean_diag(False)
        dg_m["accuracy_pct"] = 97.90
        dc_m["accuracy_pct"] = 98.05
        r_m = cmp27.evaluate_mat_pair(p_mat, p_mat, dg_m, dc_m, tight, mode="with_dissurf")
        self.assertEqual(r_m["verdict"], "FAIL")
        self.assertIs(r_m["preconditions"]["accuracy_ok"], False)

    def test_b2_pass4_blo_spelling_out_schedule_and_unparsed_mat_guards(self):
        # Probe 1: SWAN abbreviated 'BLO' spelling for second.mat omitted from manifest -> gpu/cpu/score ALL rc=1!
        pkg_blo = os.path.join(self.td, "pkg_blo_second")
        bd = os.path.join(pkg_blo, "basins", "b1")
        os.makedirs(bd)
        with open(os.path.join(bd, "child_with_dissurf.swn"), "w", encoding="ascii") as f:
            f.write(
                "BLO 'COMPGRID' NOHEAD 'child.mat' LAY 3 DEP HS RTP TM01 DIR DSPR QB DISSU\n"
                "BLO 'COMPGRID' NOHEAD 'second.mat' LAY 3 DEP HS RTP TM01 DIR DSPR QB DISSU\n"
            )
        with open(os.path.join(bd, "child_no_dissurf.swn"), "w", encoding="ascii") as f:
            f.write(
                "BLO 'COMPGRID' NOHEAD 'child.mat' LAY 3 DEP HS RTP TM01 DIR DSPR QB\n"
                "BLO 'COMPGRID' NOHEAD 'second.mat' LAY 3 DEP HS RTP TM01 DIR DSPR QB\n"
            )
        ev.atomic_dump_json(
            {"basins": [{"basin": "b1", "dir": "basins/b1", "expected_outputs": ["child.mat"]}]},
            os.path.join(pkg_blo, "manifest.json"),
        )
        basins_blo = cmp27.discover_basins(pkg_blo)
        self.assertIn("second.mat", basins_blo[0]["expected_mats"]["with_dissurf"])
        self.assertIn("second.mat", basins_blo[0]["expected_mats"]["no_dissurf"])

        lock_path = os.path.join(self.td, "blo_second.lock")
        m_gpu = self._make_mock_exe("m_gpu_blo.py", True)  # only writes child.mat!
        m_cpu = self._make_mock_exe("m_cpu_blo.py", False)  # only writes child.mat!
        out_blo = os.path.join(self.td, "out_blo_second")
        self.assertEqual(cmp27.main([
            "--pkg", pkg_blo, "--swangpu", m_gpu, "--out", out_blo,
            "--phase", "gpu", "--gpu-lock", lock_path,
        ]), 1)
        self.assertEqual(cmp27.main([
            "--pkg", pkg_blo, "--nightly-exe", m_cpu, "--out", out_blo,
            "--phase", "cpu", "--cpus", "6,7", "--nightly-threads", "1", "--cpu-repeat-basins", "0",
        ]), 1)
        self.assertEqual(cmp27.main(["--pkg", pkg_blo, "--out", out_blo, "--phase", "score"]), 1)

        # Probe 2: Paired abbreviated 'OUT ... 1 HR' vs 'OUT ... 2 HR' MUST be rejected!
        pkg_out = os.path.join(self.td, "pkg_out_sched")
        bd_out = os.path.join(pkg_out, "basins", "b1")
        os.makedirs(bd_out)
        with open(os.path.join(bd_out, "child_with_dissurf.swn"), "w", encoding="ascii") as f:
            f.write("BLO 'COMPGRID' NOHEAD 'child.mat' LAY 3 DEPTH HSIGN RTP TM01 DIR DSPR QB DISSURF OUT 20261209.000000 1 HR\n")
        with open(os.path.join(bd_out, "child_no_dissurf.swn"), "w", encoding="ascii") as f:
            f.write("BLO 'COMPGRID' NOHEAD 'child.mat' LAY 3 DEPTH HSIGN RTP TM01 DIR DSPR QB OUT 20261209.000000 2 HR\n")
        with self.assertRaises(cmp27.CompareError):
            cmp27.discover_basins(pkg_out)

        # Probe 3: Paired decks differing on a non-BLO* physics line (WIND 5 vs WIND 6) MUST be rejected!
        pkg_phys = os.path.join(self.td, "pkg_phys_diff")
        bd_phys = os.path.join(pkg_phys, "basins", "b1")
        os.makedirs(bd_phys)
        with open(os.path.join(bd_phys, "child_with_dissurf.swn"), "w", encoding="ascii") as f:
            f.write("WIND 5.0 270.0\nBLOCK 'COMPGRID' NOHEAD 'child.mat' LAYOUT 3 DEPTH HSIGN RTP TM01 DIR DSPR QB DISSURF\n")
        with open(os.path.join(bd_phys, "child_no_dissurf.swn"), "w", encoding="ascii") as f:
            f.write("WIND 6.0 270.0\nBLOCK 'COMPGRID' NOHEAD 'child.mat' LAYOUT 3 DEPTH HSIGN RTP TM01 DIR DSPR QB\n")
        with self.assertRaises(cmp27.CompareError):
            cmp27.discover_basins(pkg_phys)

        # Probe 4: Unparsed quoted *.mat outside BLO* statement MUST fail closed!
        pkg_unp = os.path.join(self.td, "pkg_unparsed_mat")
        bd_unp = os.path.join(pkg_unp, "basins", "b1")
        os.makedirs(bd_unp)
        with open(os.path.join(bd_unp, "child_with_dissurf.swn"), "w", encoding="ascii") as f:
            f.write(
                "BLOCK 'COMPGRID' NOHEAD 'child.mat' LAYOUT 3 DEPTH HSIGN RTP TM01 DIR DSPR QB DISSURF\n"
                "TABLE 'P' NOHEAD 'sneaky.mat' HS\n"
            )
        with open(os.path.join(bd_unp, "child_no_dissurf.swn"), "w", encoding="ascii") as f:
            f.write(
                "BLOCK 'COMPGRID' NOHEAD 'child.mat' LAYOUT 3 DEPTH HSIGN RTP TM01 DIR DSPR QB\n"
                "TABLE 'P' NOHEAD 'sneaky.mat' HS\n"
            )
        with self.assertRaises(cmp27.CompareError):
            cmp27.discover_basins(pkg_unp)

    def test_b2_pass5_inline_dollar_comments_trailing_space_and_blo_frame_mat(self):
        # Probe 1: Paired WIND $ note $ 5.0 270 vs WIND $ note $ 6.0 270 MUST be rejected!
        pkg_w = os.path.join(self.td, "pkg_p5_wind_inline")
        bd_w = os.path.join(pkg_w, "basins", "b1")
        os.makedirs(bd_w)
        with open(os.path.join(bd_w, "child_with_dissurf.swn"), "w", encoding="ascii") as f:
            f.write(
                "WIND $ note $ 5.0 270\n"
                "BLOCK 'COMPGRID' NOHEAD 'child.mat' LAYOUT 3 DEPTH HSIGN RTP TM01 DIR DSPR QB DISSURF\n"
            )
        with open(os.path.join(bd_w, "child_no_dissurf.swn"), "w", encoding="ascii") as f:
            f.write(
                "WIND $ note $ 6.0 270\n"
                "BLOCK 'COMPGRID' NOHEAD 'child.mat' LAYOUT 3 DEPTH HSIGN RTP TM01 DIR DSPR QB\n"
            )
        with self.assertRaises(cmp27.CompareError):
            cmp27.discover_basins(pkg_w)

        # Probe 2: Paired `$ note $ BLO 'COMPGRID' NOHEAD 'second.mat' LAY 3 ...` omitted from manifest -> rc 1/1/1!
        pkg_inl = os.path.join(self.td, "pkg_p5_inline_blo")
        bd_inl = os.path.join(pkg_inl, "basins", "b1")
        os.makedirs(bd_inl)
        with open(os.path.join(bd_inl, "child_with_dissurf.swn"), "w", encoding="ascii") as f:
            f.write(
                "BLOCK 'COMPGRID' NOHEAD 'child.mat' LAYOUT 3 DEPTH HSIGN RTP TM01 DIR DSPR QB DISSURF\n"
                "$ note $ BLO 'COMPGRID' NOHEAD 'second.mat' LAY 3 DEPTH HSIGN RTP TM01 DIR DSPR QB DISSURF\n"
            )
        with open(os.path.join(bd_inl, "child_no_dissurf.swn"), "w", encoding="ascii") as f:
            f.write(
                "BLOCK 'COMPGRID' NOHEAD 'child.mat' LAYOUT 3 DEPTH HSIGN RTP TM01 DIR DSPR QB\n"
                "$ note $ BLO 'COMPGRID' NOHEAD 'second.mat' LAY 3 DEPTH HSIGN RTP TM01 DIR DSPR QB\n"
            )
        ev.atomic_dump_json(
            {"basins": [{"basin": "b1", "dir": "basins/b1", "expected_outputs": ["child.mat"]}]},
            os.path.join(pkg_inl, "manifest.json"),
        )
        basins_inl = cmp27.discover_basins(pkg_inl)
        self.assertIn("second.mat", basins_inl[0]["expected_mats"]["with_dissurf"])
        lock_p = os.path.join(self.td, "p5_inl.lock")
        m_gpu = self._make_mock_exe("m_gpu_p5_inl.py", True)  # writes only child.mat
        m_cpu = self._make_mock_exe("m_cpu_p5_inl.py", False)  # writes only child.mat
        out_inl = os.path.join(self.td, "out_p5_inl")
        self.assertEqual(cmp27.main([
            "--pkg", pkg_inl, "--swangpu", m_gpu, "--out", out_inl, "--phase", "gpu", "--gpu-lock", lock_p,
        ]), 1)
        self.assertEqual(cmp27.main([
            "--pkg", pkg_inl, "--nightly-exe", m_cpu, "--out", out_inl,
            "--phase", "cpu", "--cpus", "6,7", "--nightly-threads", "1", "--cpu-repeat-basins", "0",
        ]), 1)
        self.assertEqual(cmp27.main(["--pkg", pkg_inl, "--out", out_inl, "--phase", "score"]), 1)

        # Probe 3: Quoted 'second.mat ' (trailing space) MUST fail closed under Lock 1!
        pkg_sp = os.path.join(self.td, "pkg_p5_trail_space")
        bd_sp = os.path.join(pkg_sp, "basins", "b1")
        os.makedirs(bd_sp)
        with open(os.path.join(bd_sp, "child_with_dissurf.swn"), "w", encoding="ascii") as f:
            f.write(
                "BLOCK 'COMPGRID' NOHEAD 'child.mat' LAYOUT 3 DEPTH HSIGN RTP TM01 DIR DSPR QB DISSURF\n"
                "BLO 'COMPGRID' NOHEAD 'second.mat ' LAY 3 DEPTH HSIGN RTP TM01 DIR DSPR QB DISSURF\n"
            )
        with open(os.path.join(bd_sp, "child_no_dissurf.swn"), "w", encoding="ascii") as f:
            f.write(
                "BLOCK 'COMPGRID' NOHEAD 'child.mat' LAYOUT 3 DEPTH HSIGN RTP TM01 DIR DSPR QB\n"
                "BLO 'COMPGRID' NOHEAD 'second.mat ' LAY 3 DEPTH HSIGN RTP TM01 DIR DSPR QB\n"
            )
        with self.assertRaises(cmp27.CompareError):
            cmp27.discover_basins(pkg_sp)

        # Probe 4: BLO 'frame.mat' NOHEAD 'table.dat' ... MUST be rejected (ambiguous .mat in frame position)!
        pkg_fr = os.path.join(self.td, "pkg_p5_frame_mat")
        bd_fr = os.path.join(pkg_fr, "basins", "b1")
        os.makedirs(bd_fr)
        with open(os.path.join(bd_fr, "child_with_dissurf.swn"), "w", encoding="ascii") as f:
            f.write(
                "BLOCK 'COMPGRID' NOHEAD 'child.mat' LAYOUT 3 DEPTH HSIGN RTP TM01 DIR DSPR QB DISSURF\n"
                "BLO 'frame.mat' NOHEAD 'table.dat' LAY 3 DEPTH HSIGN\n"
            )
        with open(os.path.join(bd_fr, "child_no_dissurf.swn"), "w", encoding="ascii") as f:
            f.write(
                "BLOCK 'COMPGRID' NOHEAD 'child.mat' LAYOUT 3 DEPTH HSIGN RTP TM01 DIR DSPR QB\n"
                "BLO 'frame.mat' NOHEAD 'table.dat' LAY 3 DEPTH HSIGN\n"
            )
        with self.assertRaises(cmp27.CompareError):
            cmp27.discover_basins(pkg_fr)

        # Probe 5: Redefining SWAN comment character (SET COMMENT '#') MUST fail closed!
        pkg_cm = os.path.join(self.td, "pkg_p5_set_comment")
        bd_cm = os.path.join(pkg_cm, "basins", "b1")
        os.makedirs(bd_cm)
        with open(os.path.join(bd_cm, "child_with_dissurf.swn"), "w", encoding="ascii") as f:
            f.write("SET COMMENT '#'\nBLOCK 'COMPGRID' NOHEAD 'child.mat' LAYOUT 3 DEPTH HSIGN RTP TM01 DIR DSPR QB DISSURF\n")
        with open(os.path.join(bd_cm, "child_no_dissurf.swn"), "w", encoding="ascii") as f:
            f.write("SET COMMENT '#'\nBLOCK 'COMPGRID' NOHEAD 'child.mat' LAYOUT 3 DEPTH HSIGN RTP TM01 DIR DSPR QB\n")
        with self.assertRaises(cmp27.CompareError):
            cmp27.discover_basins(pkg_cm)

    def test_b2_pass6_double_lock_strict_blo_and_postrun_workdir_mat_census(self):
        # Lock 1 probes: FNAME='second.mat', 'second.mat.extra', ' leading.mat', 'second.mat ', NOH, HEA -> ALL REFUSED!
        bad_lines = (
            ("fname_eq", "BLO 'COMPGRID' NOHEAD FNAME='second.mat' LAY 3 DEPTH HSIGN RTP TM01 DIR DSPR QB"),
            ("extra_suffix", "BLO 'COMPGRID' NOHEAD 'second.mat.extra' LAY 3 DEPTH HSIGN RTP TM01 DIR DSPR QB"),
            ("leading_space", "BLO 'COMPGRID' NOHEAD ' leading.mat' LAY 3 DEPTH HSIGN RTP TM01 DIR DSPR QB"),
            ("trailing_space", "BLO 'COMPGRID' NOHEAD 'second.mat ' LAY 3 DEPTH HSIGN RTP TM01 DIR DSPR QB"),
            ("bad_noh", "BLO 'COMPGRID' NOH 'second.mat' LAY 3 DEPTH HSIGN RTP TM01 DIR DSPR QB"),
            ("bad_hea", "BLO 'COMPGRID' HEA 'second.mat' LAY 3 DEPTH HSIGN RTP TM01 DIR DSPR QB"),
        )
        lock_p = os.path.join(self.td, "p6_dl.lock")
        m_gpu = self._make_mock_exe("m_gpu_p6.py", True)
        m_cpu = self._make_mock_exe("m_cpu_p6.py", False)
        for label, bad_blo in bad_lines:
            pdir = os.path.join(self.td, f"pkg_p6_{label}")
            bd = os.path.join(pdir, "basins", "b1")
            os.makedirs(bd)
            with open(os.path.join(bd, "child_with_dissurf.swn"), "w", encoding="ascii") as f:
                f.write(
                    "BLOCK 'COMPGRID' NOHEAD 'child.mat' LAYOUT 3 DEPTH HSIGN RTP TM01 DIR DSPR QB DISSURF\n"
                    f"{bad_blo} DISSURF\n"
                )
            with open(os.path.join(bd, "child_no_dissurf.swn"), "w", encoding="ascii") as f:
                f.write(
                    "BLOCK 'COMPGRID' NOHEAD 'child.mat' LAYOUT 3 DEPTH HSIGN RTP TM01 DIR DSPR QB\n"
                    f"{bad_blo}\n"
                )
            ev.atomic_dump_json(
                {"basins": [{"basin": "b1", "dir": "basins/b1", "expected_outputs": ["child.mat"]}]},
                os.path.join(pdir, "manifest.json"),
            )
            out_p = os.path.join(self.td, f"out_p6_{label}")
            for argv in (
                ["--pkg", pdir, "--swangpu", m_gpu, "--out", out_p, "--phase", "gpu", "--gpu-lock", lock_p],
                ["--pkg", pdir, "--nightly-exe", m_cpu, "--out", out_p, "--phase", "cpu", "--cpus", "6,7", "--nightly-threads", "1", "--cpu-repeat-basins", "0"],
                ["--pkg", pdir, "--out", out_p, "--phase", "score"],
            ):
                with self.assertRaises(cmp27.CompareError, msg=f"{label} argv={argv} must fail closed"):
                    cmp27.main(argv)

        # Positive header syntax check: NOHEAD, HEAD, HEADER parse cleanly with exact header_mode
        for hdr_kw, exp_mode in (("NOHEAD", "NOHEAD"), ("HEAD", "HEAD"), ("HEADER", "HEAD")):
            dp = os.path.join(self.td, f"ok_{hdr_kw}.swn")
            with open(dp, "w", encoding="ascii") as f:
                f.write(f"BLO 'COMPGRID' {hdr_kw} 'child.mat' LAY 3 DEPTH HSIGN RTP TM01 DIR DSPR QB\n")
            parsed = cmp27.parse_deck_mat_blocks(dp)
            self.assertEqual(parsed["child.mat"]["specs"][0][1], exp_mode)

        # Lock 2 probe: post-run unexpected 'extra.mat.out' written by mock solver in workdir -> gpu/cpu/score ALL rc=1!
        pkg_l2 = self._make_valid_pkg("pkg_p6_lock2")
        def _mk_extra_mat_exe(name, is_gpu):
            p = os.path.join(self.td, name)
            with open(p, "w", encoding="utf-8") as f:
                f.write(
                    f"#!{sys.executable}\n"
                    "import sys\n"
                    f"sys.path.insert(0, {os.path.join(ROOT, 'scripts')!r})\n"
                    "import compare_27basins_1h as c\n"
                    "deck = open('INPUT', encoding='ascii').read()\n"
                    "inc = 'DISSURF' in deck\n"
                    "c.write_mat5('child.mat', c._make_sample_fields(include_ssurf=inc))\n"
                    "c.write_mat5('extra.mat.out', c._make_sample_fields(include_ssurf=inc))\n"
                    f"open('PRINT', 'w').write({'\" SWG: solve backend=cuda reason=ok\\\\n accuracy OK in  99.20 % of wet grid points ( 98.00 % required)\\\\n\"' if is_gpu else '\" accuracy OK in  99.20 % of wet grid points ( 98.00 % required)\\\\n\"'})\n"
                    + ("open('swg_run.jsonl', 'w').write(c.make_real_swg_jsonl())\n" if is_gpu else "")
                    + "open('norm_end', 'w').write('')\n"
                )
            os.chmod(p, 0o755)
            return p

        m_gpu_x = _mk_extra_mat_exe("m_gpu_extra_mat.py", True)
        m_cpu_x = _mk_extra_mat_exe("m_cpu_extra_mat.py", False)
        out_l2 = os.path.join(self.td, "out_p6_lock2")
        self.assertEqual(cmp27.main([
            "--pkg", pkg_l2, "--swangpu", m_gpu_x, "--out", out_l2, "--phase", "gpu", "--gpu-lock", lock_p,
        ]), 1)
        self.assertEqual(cmp27.main([
            "--pkg", pkg_l2, "--nightly-exe", m_cpu_x, "--out", out_l2,
            "--phase", "cpu", "--cpus", "6,7", "--nightly-threads", "1", "--cpu-repeat-basins", "0",
        ]), 1)
        self.assertEqual(cmp27.main(["--pkg", pkg_l2, "--out", out_l2, "--phase", "score"]), 1)
        rep_l2 = ev.load_strict(os.path.join(out_l2, "report.json"))
        self.assertEqual(rep_l2["basins"]["b1"]["gpu"]["with_dissurf"]["unexpected_mat_files"], ["extra.mat.out"])
        self.assertEqual(rep_l2["basins"]["b1"]["cpu"]["with_dissurf"]["unexpected_mat_files"], ["extra.mat.out"])

    def test_b2_pass7_lock2_cpu_repeat_and_staged_mat_hash_exemption(self):
        lock_p = os.path.join(self.td, "p7_lock2.lock")
        m_gpu = self._make_mock_exe("m_gpu_p7.py", True)
        m_cpu_clean = self._make_mock_exe("m_cpu_p7_clean.py", False)

        # Probe 1: --cpu-repeat-basins 1 where ONLY the repeat emits extra.mat.out (identical child.mat) ->
        # --phase cpu AND --phase score MUST BOTH return 1, with unexpected_mat_files persisted & deterministic_0bit=False!
        pkg_rep = self._make_valid_pkg("pkg_p7_rep")
        m_cpu_rep_extra = os.path.join(self.td, "m_cpu_p7_rep_extra.py")
        with open(m_cpu_rep_extra, "w", encoding="utf-8") as f:
            f.write(
                f"#!{sys.executable}\n"
                "import os, sys\n"
                f"sys.path.insert(0, {os.path.join(ROOT, 'scripts')!r})\n"
                "import compare_27basins_1h as c\n"
                "deck = open('INPUT', encoding='ascii').read()\n"
                "inc = 'DISSURF' in deck\n"
                "c.write_mat5('child.mat', c._make_sample_fields(include_ssurf=inc))\n"
                "if os.path.basename(os.getcwd()).startswith('cpurep_'):\n"
                "    c.write_mat5('extra.mat.out', c._make_sample_fields(include_ssurf=inc))\n"
                "open('PRINT', 'w').write(' accuracy OK in  99.20 % of wet grid points ( 98.00 % required)\\n')\n"
                "open('norm_end', 'w').write('')\n"
            )
        os.chmod(m_cpu_rep_extra, 0o755)
        out_rep = os.path.join(self.td, "out_p7_rep")
        self.assertEqual(cmp27.main([
            "--pkg", pkg_rep, "--swangpu", m_gpu, "--out", out_rep, "--phase", "gpu", "--gpu-lock", lock_p,
        ]), 0)
        self.assertEqual(cmp27.main([
            "--pkg", pkg_rep, "--nightly-exe", m_cpu_rep_extra, "--out", out_rep,
            "--phase", "cpu", "--cpus", "6,7", "--nightly-threads", "1", "--cpu-repeat-basins", "1",
        ]), 1)
        rep_bad = ev.load_strict(os.path.join(out_rep, "report.json"))
        self.assertIs(rep_bad["summary"]["cpu_phase_ok"], False)
        self.assertIs(rep_bad["cpu_repeat"]["ran"], True)
        for m in ("with_dissurf", "no_dissurf"):
            rr = rep_bad["cpu_repeat"]["basins"]["b1"][m]
            self.assertEqual(rr["unexpected_mat_files"], ["extra.mat.out"])
            self.assertIs(rr["deterministic_0bit"], False)
            self.assertIs(rr["phase_ok"], False)
        self.assertEqual(cmp27.main(["--pkg", pkg_rep, "--out", out_rep, "--phase", "score"]), 1)
        rep_bad_scored = ev.load_strict(os.path.join(out_rep, "report.json"))
        self.assertEqual(rep_bad_scored["summary"]["overall_verdict"], "FAIL")
        self.assertEqual(rep_bad_scored["basins"]["b1"]["verdict"], "FAIL")

        # Tamper control on clean repeat run: stripping or corrupting unexpected_mat_files in report.json -> score rc=1!
        out_rep_ok = os.path.join(self.td, "out_p7_rep_ok")
        self.assertEqual(cmp27.main([
            "--pkg", pkg_rep, "--swangpu", m_gpu, "--out", out_rep_ok, "--phase", "gpu", "--gpu-lock", lock_p,
        ]), 0)
        self.assertEqual(cmp27.main([
            "--pkg", pkg_rep, "--nightly-exe", m_cpu_clean, "--out", out_rep_ok,
            "--phase", "cpu", "--cpus", "6,7", "--nightly-threads", "1", "--cpu-repeat-basins", "1",
        ]), 0)
        self.assertEqual(cmp27.main(["--pkg", pkg_rep, "--out", out_rep_ok, "--phase", "score"]), 0)
        rpath_ok = os.path.join(out_rep_ok, "report.json")
        rep_t = ev.load_strict(rpath_ok)
        del rep_t["cpu_repeat"]["basins"]["b1"]["with_dissurf"]["unexpected_mat_files"]
        ev.atomic_dump_json(rep_t, rpath_ok, indent=2)
        self.assertEqual(cmp27.main(["--pkg", pkg_rep, "--out", out_rep_ok, "--phase", "score"]), 1)
        rep_t["cpu_repeat"]["basins"]["b1"]["with_dissurf"]["unexpected_mat_files"] = "not-a-list"
        ev.atomic_dump_json(rep_t, rpath_ok, indent=2)
        self.assertEqual(cmp27.main(["--pkg", pkg_rep, "--out", out_rep_ok, "--phase", "score"]), 1)

        # Probe 2: Pre-staged text input extra.mat.out — untouched control passes (0/0/0);
        # atomic rename (output.tmp -> extra.mat.out) MUST fail gpu/cpu/score (1/1/1)!
        pkg_staged = self._make_valid_pkg("pkg_p7_staged")
        with open(os.path.join(pkg_staged, "basins", "b1", "extra.mat.out"), "w", encoding="ascii") as f:
            f.write("pre-staged read-only text input\n")

        # Control: untouched staged extra.mat.out -> 0/0/0 PASS (bitgleich)
        out_st_ok = os.path.join(self.td, "out_p7_staged_ok")
        self.assertEqual(cmp27.main([
            "--pkg", pkg_staged, "--swangpu", m_gpu, "--out", out_st_ok, "--phase", "gpu", "--gpu-lock", lock_p,
        ]), 0)
        self.assertEqual(cmp27.main([
            "--pkg", pkg_staged, "--nightly-exe", m_cpu_clean, "--out", out_st_ok,
            "--phase", "cpu", "--cpus", "6,7", "--nightly-threads", "1", "--cpu-repeat-basins", "1",
        ]), 0)
        self.assertEqual(cmp27.main(["--pkg", pkg_staged, "--out", out_st_ok, "--phase", "score"]), 0)
        rep_st_ok = ev.load_strict(os.path.join(out_st_ok, "report.json"))
        self.assertEqual(rep_st_ok["summary"]["overall_verdict"], "PASS (bitgleich)")
        self.assertEqual(rep_st_ok["basins"]["b1"]["gpu"]["with_dissurf"]["unexpected_mat_files"], [])
        self.assertEqual(rep_st_ok["basins"]["b1"]["cpu"]["with_dissurf"]["unexpected_mat_files"], [])
        self.assertEqual(rep_st_ok["cpu_repeat"]["basins"]["b1"]["with_dissurf"]["unexpected_mat_files"], [])

        # Atomic rename replacement over staged extra.mat.out -> 1/1/1 FAIL!
        def _mk_rename_over_staged_exe(name, is_gpu):
            p = os.path.join(self.td, name)
            with open(p, "w", encoding="utf-8") as f:
                f.write(
                    f"#!{sys.executable}\n"
                    "import os, sys\n"
                    f"sys.path.insert(0, {os.path.join(ROOT, 'scripts')!r})\n"
                    "import compare_27basins_1h as c\n"
                    "deck = open('INPUT', encoding='ascii').read()\n"
                    "inc = 'DISSURF' in deck\n"
                    "c.write_mat5('child.mat', c._make_sample_fields(include_ssurf=inc))\n"
                    "c.write_mat5('output.tmp', c._make_sample_fields(include_ssurf=inc))\n"
                    "os.replace('output.tmp', 'extra.mat.out')\n"
                    f"open('PRINT', 'w').write({'\" SWG: solve backend=cuda reason=ok\\\\n accuracy OK in  99.20 % of wet grid points ( 98.00 % required)\\\\n\"' if is_gpu else '\" accuracy OK in  99.20 % of wet grid points ( 98.00 % required)\\\\n\"'})\n"
                    + ("open('swg_run.jsonl', 'w').write(c.make_real_swg_jsonl())\n" if is_gpu else "")
                    + "open('norm_end', 'w').write('')\n"
                )
            os.chmod(p, 0o755)
            return p

        m_gpu_ren = _mk_rename_over_staged_exe("m_gpu_p7_ren.py", True)
        m_cpu_ren = _mk_rename_over_staged_exe("m_cpu_p7_ren.py", False)
        out_st_bad = os.path.join(self.td, "out_p7_staged_bad")
        self.assertEqual(cmp27.main([
            "--pkg", pkg_staged, "--swangpu", m_gpu_ren, "--out", out_st_bad, "--phase", "gpu", "--gpu-lock", lock_p,
        ]), 1)
        self.assertEqual(cmp27.main([
            "--pkg", pkg_staged, "--nightly-exe", m_cpu_ren, "--out", out_st_bad,
            "--phase", "cpu", "--cpus", "6,7", "--nightly-threads", "1", "--cpu-repeat-basins", "0",
        ]), 1)
        self.assertEqual(cmp27.main(["--pkg", pkg_staged, "--out", out_st_bad, "--phase", "score"]), 1)
        rep_st_bad = ev.load_strict(os.path.join(out_st_bad, "report.json"))
        self.assertEqual(rep_st_bad["summary"]["overall_verdict"], "FAIL")
        self.assertEqual(rep_st_bad["basins"]["b1"]["gpu"]["with_dissurf"]["unexpected_mat_files"], ["extra.mat.out"])
        self.assertEqual(rep_st_bad["basins"]["b1"]["cpu"]["with_dissurf"]["unexpected_mat_files"], ["extra.mat.out"])

        # Direct unit checks: same-bytes atomic rename, in-place overwrite, and symlink replacement ALL break exemption!
        uwd = os.path.join(self.td, "p7_unit_wd")
        os.makedirs(uwd)
        orig_bytes = b"pre-staged read-only text input\n"
        sp = os.path.join(uwd, "extra.mat.out")
        with open(sp, "wb") as f:
            f.write(orig_bytes)
        snap = cmp27.snapshot_staged_mat_hashes(uwd)
        self.assertEqual(cmp27.find_unexpected_mat_files(uwd, ["child.mat"], staged_mat_hashes=snap), [])
        # Same-bytes atomic rename (new inode!) -> caught
        tp = os.path.join(uwd, "same.tmp")
        with open(tp, "wb") as f:
            f.write(orig_bytes)
        os.replace(tp, sp)
        self.assertEqual(cmp27.find_unexpected_mat_files(uwd, ["child.mat"], staged_mat_hashes=snap), ["extra.mat.out"])
        # Re-snapshot, then in-place overwrite -> caught
        snap2 = cmp27.snapshot_staged_mat_hashes(uwd)
        with open(sp, "wb") as f:
            f.write(b"mutated bytes")
        self.assertEqual(cmp27.find_unexpected_mat_files(uwd, ["child.mat"], staged_mat_hashes=snap2), ["extra.mat.out"])
        # Re-snapshot, then symlink to copy of identical bytes -> caught
        snap3 = cmp27.snapshot_staged_mat_hashes(uwd)
        cp_ext = os.path.join(self.td, "p7_ext_copy.txt")
        with open(cp_ext, "wb") as f:
            f.write(b"mutated bytes")
        os.unlink(sp)
        os.symlink(cp_ext, sp)
        self.assertEqual(cmp27.find_unexpected_mat_files(uwd, ["child.mat"], staged_mat_hashes=snap3), ["extra.mat.out"])

    def test_b2_pass8_symlink_to_dir_and_dir_over_staged_mat_fails_all_phases(self):
        lock_p = os.path.join(self.td, "p8_dirlink.lock")
        pkg_dir = self._make_valid_pkg("pkg_p8_dirlink")
        with open(os.path.join(pkg_dir, "basins", "b1", "extra.mat.out"), "w", encoding="ascii") as f:
            f.write("pre-staged text input\n")

        def _mk_dirlink_exe(name, is_gpu):
            p = os.path.join(self.td, name)
            with open(p, "w", encoding="utf-8") as f:
                f.write(
                    f"#!{sys.executable}\n"
                    "import os, sys\n"
                    f"sys.path.insert(0, {os.path.join(ROOT, 'scripts')!r})\n"
                    "import compare_27basins_1h as c\n"
                    "deck = open('INPUT', encoding='ascii').read()\n"
                    "inc = 'DISSURF' in deck\n"
                    "c.write_mat5('child.mat', c._make_sample_fields(include_ssurf=inc))\n"
                    "os.makedirs('target_dir', exist_ok=True)\n"
                    "os.unlink('extra.mat.out')\n"
                    "os.symlink('target_dir', 'extra.mat.out')\n"
                    f"open('PRINT', 'w').write({'\" SWG: solve backend=cuda reason=ok\\\\n accuracy OK in  99.20 % of wet grid points ( 98.00 % required)\\\\n\"' if is_gpu else '\" accuracy OK in  99.20 % of wet grid points ( 98.00 % required)\\\\n\"'})\n"
                    + ("open('swg_run.jsonl', 'w').write(c.make_real_swg_jsonl())\n" if is_gpu else "")
                    + "open('norm_end', 'w').write('')\n"
                )
            os.chmod(p, 0o755)
            return p

        m_gpu = _mk_dirlink_exe("m_gpu_p8_dirlink.py", True)
        m_cpu = _mk_dirlink_exe("m_cpu_p8_dirlink.py", False)
        out_dir = os.path.join(self.td, "out_p8_dirlink")
        self.assertEqual(cmp27.main([
            "--pkg", pkg_dir, "--swangpu", m_gpu, "--out", out_dir, "--phase", "gpu", "--gpu-lock", lock_p,
        ]), 1)
        self.assertEqual(cmp27.main([
            "--pkg", pkg_dir, "--nightly-exe", m_cpu, "--out", out_dir,
            "--phase", "cpu", "--cpus", "6,7", "--nightly-threads", "1", "--cpu-repeat-basins", "0",
        ]), 1)
        self.assertEqual(cmp27.main(["--pkg", pkg_dir, "--out", out_dir, "--phase", "score"]), 1)
        rep = ev.load_strict(os.path.join(out_dir, "report.json"))
        self.assertEqual(rep["summary"]["overall_verdict"], "FAIL")
        self.assertEqual(rep["basins"]["b1"]["gpu"]["with_dissurf"]["unexpected_mat_files"], ["extra.mat.out"])
        self.assertEqual(rep["basins"]["b1"]["cpu"]["with_dissurf"]["unexpected_mat_files"], ["extra.mat.out"])

        # Direct unit check: real directory replacing staged file + new directory symlink matching .mat BOTH caught!
        uwd = os.path.join(self.td, "p8_unit_dir_wd")
        os.makedirs(uwd)
        sp = os.path.join(uwd, "extra.mat.out")
        with open(sp, "wb") as f:
            f.write(b"staged input\n")
        snap = cmp27.snapshot_staged_mat_hashes(uwd)
        os.unlink(sp)
        os.makedirs(sp)
        other_d = os.path.join(self.td, "p8_other_dir")
        os.makedirs(other_d)
        os.symlink(other_d, os.path.join(uwd, "newlink.mat.dir"))
        self.assertEqual(
            cmp27.find_unexpected_mat_files(uwd, ["child.mat"], staged_mat_hashes=snap),
            ["extra.mat.out", "newlink.mat.dir"],
        )

    def test_b2_pass8_score_rejects_phase_ok_false_and_deleted_repeat_mode(self):
        lock_p = os.path.join(self.td, "p8_score.lock")
        pkg_dir = self._make_valid_pkg("pkg_p8_score")
        m_gpu = self._make_mock_exe("m_gpu_p8_score.py", True)
        m_cpu = self._make_mock_exe("m_cpu_p8_score.py", False)

        # Clean baseline with --cpu-repeat-basins 1 -> 0/0/0 PASS (bitgleich)
        out_ok = os.path.join(self.td, "out_p8_score_ok")
        self.assertEqual(cmp27.main([
            "--pkg", pkg_dir, "--swangpu", m_gpu, "--out", out_ok, "--phase", "gpu", "--gpu-lock", lock_p,
        ]), 0)
        self.assertEqual(cmp27.main([
            "--pkg", pkg_dir, "--nightly-exe", m_cpu, "--out", out_ok,
            "--phase", "cpu", "--cpus", "6,7", "--nightly-threads", "1", "--cpu-repeat-basins", "1",
        ]), 0)
        self.assertEqual(cmp27.main(["--pkg", pkg_dir, "--out", out_ok, "--phase", "score"]), 0)
        rpath = os.path.join(out_ok, "report.json")
        clean_rep = ev.load_strict(rpath)

        # 1. cpu_phase_ok=False MUST force --phase score rc=1
        rep_c = copy.deepcopy(clean_rep)
        rep_c["summary"]["cpu_phase_ok"] = False
        ev.atomic_dump_json(rep_c, rpath, indent=2)
        self.assertEqual(cmp27.main(["--pkg", pkg_dir, "--out", out_ok, "--phase", "score"]), 1)
        self.assertEqual(ev.load_strict(rpath)["summary"]["overall_verdict"], "FAIL")

        # 2. gpu_phase_ok=False MUST force --phase score rc=1
        rep_g = copy.deepcopy(clean_rep)
        rep_g["summary"]["gpu_phase_ok"] = False
        ev.atomic_dump_json(rep_g, rpath, indent=2)
        self.assertEqual(cmp27.main(["--pkg", pkg_dir, "--out", out_ok, "--phase", "score"]), 1)
        self.assertEqual(ev.load_strict(rpath)["summary"]["overall_verdict"], "FAIL")

        # 3. Deleting one repeat mode (even with cpu_phase_ok=True!) MUST force --phase score rc=1
        rep_del = copy.deepcopy(clean_rep)
        del rep_del["cpu_repeat"]["basins"]["b1"]["with_dissurf"]
        ev.atomic_dump_json(rep_del, rpath, indent=2)
        self.assertEqual(cmp27.main(["--pkg", pkg_dir, "--out", out_ok, "--phase", "score"]), 1)
        rep_del_res = ev.load_strict(rpath)
        self.assertEqual(rep_del_res["summary"]["overall_verdict"], "FAIL")
        self.assertEqual(rep_del_res["basins"]["b1"]["verdict"], "FAIL")

        # 4. Dropping the completed basin (completed < requested without stopped_reason) MUST force rc=1
        rep_drop = copy.deepcopy(clean_rep)
        rep_drop["cpu_repeat"]["basins"] = {}
        rep_drop["cpu_repeat"]["completed"] = 0
        rep_drop["cpu_repeat"]["ran"] = False
        ev.atomic_dump_json(rep_drop, rpath, indent=2)
        self.assertEqual(cmp27.main(["--pkg", pkg_dir, "--out", out_ok, "--phase", "score"]), 1)

        # 5. Realistic probe: repeat fails on with_dissurf -> cpu rc=1 (cpu_phase_ok=False);
        # deleting the failed repeat mode entry MUST STILL return rc=1 in --phase score!
        m_cpu_one_fail = os.path.join(self.td, "m_cpu_p8_one_fail.py")
        with open(m_cpu_one_fail, "w", encoding="utf-8") as f:
            f.write(
                f"#!{sys.executable}\n"
                "import os, sys\n"
                f"sys.path.insert(0, {os.path.join(ROOT, 'scripts')!r})\n"
                "import compare_27basins_1h as c\n"
                "deck = open('INPUT', encoding='ascii').read()\n"
                "inc = 'DISSURF' in deck\n"
                "c.write_mat5('child.mat', c._make_sample_fields(include_ssurf=inc))\n"
                "if inc and os.path.basename(os.getcwd()).startswith('cpurep_'):\n"
                "    c.write_mat5('extra.mat.out', c._make_sample_fields(include_ssurf=inc))\n"
                "open('PRINT', 'w').write(' accuracy OK in  99.20 % of wet grid points ( 98.00 % required)\\n')\n"
                "open('norm_end', 'w').write('')\n"
            )
        os.chmod(m_cpu_one_fail, 0o755)
        out_real = os.path.join(self.td, "out_p8_real_del")
        self.assertEqual(cmp27.main([
            "--pkg", pkg_dir, "--swangpu", m_gpu, "--out", out_real, "--phase", "gpu", "--gpu-lock", lock_p,
        ]), 0)
        self.assertEqual(cmp27.main([
            "--pkg", pkg_dir, "--nightly-exe", m_cpu_one_fail, "--out", out_real,
            "--phase", "cpu", "--cpus", "6,7", "--nightly-threads", "1", "--cpu-repeat-basins", "1",
        ]), 1)
        rp2 = os.path.join(out_real, "report.json")
        r2 = ev.load_strict(rp2)
        self.assertIs(r2["summary"]["cpu_phase_ok"], False)
        del r2["cpu_repeat"]["basins"]["b1"]["with_dissurf"]
        ev.atomic_dump_json(r2, rp2, indent=2)
        self.assertEqual(cmp27.main(["--pkg", pkg_dir, "--out", out_real, "--phase", "score"]), 1)
        self.assertEqual(ev.load_strict(rp2)["summary"]["overall_verdict"], "FAIL")

    def test_b2_pass9_partial_stop_prefix_and_manifest_binding(self):
        # Pass-8 exact probe 1: 2-basin run stopping at 179s margin before b2/no_dissurf ->
        # untampered score passes (0), deleting b1/with_dissurf fails score (1) BOTH by digest AND by exact prefix!
        lock_p = os.path.join(self.td, "p9_prefix.lock")
        pkg_dir = os.path.join(self.td, "pkg_p9_2b")
        manifest_basins = []
        for bn in ("b1", "b2"):
            bd = os.path.join(pkg_dir, "basins", bn)
            os.makedirs(bd)
            with open(os.path.join(bd, "child_with_dissurf.swn"), "w", encoding="ascii") as f:
                f.write("BLOCK 'COMPGRID' NOHEAD 'child.mat' LAYOUT 3 DEPTH HSIGN RTP TM01 DIR DSPR QB DISSURF\n")
            with open(os.path.join(bd, "child_no_dissurf.swn"), "w", encoding="ascii") as f:
                f.write("BLOCK 'COMPGRID' NOHEAD 'child.mat' LAYOUT 3 DEPTH HSIGN RTP TM01 DIR DSPR QB\n")
            manifest_basins.append({"basin": bn, "dir": f"basins/{bn}", "expected_outputs": ["child.mat"]})
        ev.atomic_dump_json({"basins": manifest_basins}, os.path.join(pkg_dir, "manifest.json"))

        m_gpu = self._make_mock_exe("m_gpu_p9_2b.py", True)
        m_cpu = self._make_mock_exe("m_cpu_p9_2b.py", False)
        out_dir = os.path.join(self.td, "out_p9_2b")
        self.assertEqual(cmp27.main([
            "--pkg", pkg_dir, "--swangpu", m_gpu, "--out", out_dir, "--phase", "gpu", "--gpu-lock", lock_p,
        ]), 0)

        # Inject 179s margin specifically before b2/no_dissurf (after 2 repeat launches: b1/no_dissurf & b1/with_dissurf)
        orig_run_cpu_job = cmp27._run_one_cpu_job
        cpurep_done = [0]

        def _counting_cpu_job(*a, **kw):
            res = orig_run_cpu_job(*a, **kw)
            if len(a) > 10 and a[10] == "cpurep":
                cpurep_done[0] += 1
            return res

        def _fake_seconds_until(dl):
            if dl is None:
                return None
            return 179.0 if cpurep_done[0] >= 2 else 600.0

        cpu_dl = cmp27.utc_iso(cmp27.utc_now() + datetime.timedelta(seconds=600))
        with mock.patch.object(cmp27, "_run_one_cpu_job", side_effect=_counting_cpu_job), \
             mock.patch.object(cmp27, "seconds_until", side_effect=_fake_seconds_until):
            self.assertEqual(cmp27.main([
                "--pkg", pkg_dir, "--nightly-exe", m_cpu, "--out", out_dir,
                "--phase", "cpu", "--cpus", "6,7", "--nightly-threads", "1",
                "--cpu-repeat-basins", "2", "--cpu-deadline-utc", cpu_dl,
            ]), 0)

        rpath = os.path.join(out_dir, "report.json")
        mpath = os.path.join(out_dir, "raw_cpu_sha256.json")
        rep = ev.load_strict(rpath)
        cman = ev.load_strict(mpath)
        self.assertEqual(rep["cpu_repeat"]["stop_at"], ["b2", "no_dissurf"])
        self.assertEqual(sorted(rep["cpu_repeat"]["basins"]["b1"].keys()), ["no_dissurf", "with_dissurf"])
        self.assertEqual(cman["cpu_repeat_requested"], 2)
        self.assertEqual(cman["cpu_repeat_stop_at"], ["b2", "no_dissurf"])
        self.assertEqual(cman["cpu_repeat_sha256"], cmp27._canonical_json_sha256(rep["cpu_repeat"]))

        # Untampered split --phase score MUST PASS (0, PASS (bitgleich))!
        self.assertEqual(cmp27.main(["--pkg", pkg_dir, "--out", out_dir, "--phase", "score"]), 0)
        self.assertEqual(ev.load_strict(rpath)["summary"]["overall_verdict"], "PASS (bitgleich)")

        # Tamper A1: delete only b1/with_dissurf from report.json -> score MUST FAIL (rc=1)!
        rep_a1 = copy.deepcopy(rep)
        del rep_a1["cpu_repeat"]["basins"]["b1"]["with_dissurf"]
        ev.atomic_dump_json(rep_a1, rpath, indent=2)
        self.assertEqual(cmp27.main(["--pkg", pkg_dir, "--out", out_dir, "--phase", "score"]), 1)
        self.assertEqual(ev.load_strict(rpath)["summary"]["overall_verdict"], "FAIL")

        # Tamper A2: even if manifest digest were re-signed over the tampered block, exact prefix check MUST STILL fail rc=1!
        cman_a2 = copy.deepcopy(cman)
        cman_a2["cpu_repeat_sha256"] = cmp27._canonical_json_sha256(rep_a1["cpu_repeat"])
        ev.atomic_dump_json(cman_a2, mpath, indent=2)
        rep_a2 = copy.deepcopy(rep_a1)
        rep_a2["identity"]["raw_cpu_manifest_sha256"] = ev.sha256_file(mpath)
        ev.atomic_dump_json(rep_a2, rpath, indent=2)
        self.assertEqual(cmp27.main(["--pkg", pkg_dir, "--out", out_dir, "--phase", "score"]), 1)
        rep_a2_out = ev.load_strict(rpath)
        self.assertEqual(rep_a2_out["summary"]["overall_verdict"], "FAIL")
        self.assertTrue(any("required prefix" in e for e in rep_a2_out["summary"]["cpu_repeat_errors"]))

    def test_b2_pass9_deleted_entire_cpu_repeat_block_fails_score(self):
        # Pass-8 exact probe 2: completed 1-repeat run (and 0-repeat run) with entire cpu_repeat block deleted -> score rc=1!
        lock_p = os.path.join(self.td, "p9_delblock.lock")
        pkg_dir = self._make_valid_pkg("pkg_p9_delblock")
        m_gpu = self._make_mock_exe("m_gpu_p9_db.py", True)
        m_cpu = self._make_mock_exe("m_cpu_p9_db.py", False)

        for n_rep in (1, 0):
            out_d = os.path.join(self.td, f"out_p9_db_{n_rep}")
            self.assertEqual(cmp27.main([
                "--pkg", pkg_dir, "--swangpu", m_gpu, "--out", out_d, "--phase", "gpu", "--gpu-lock", lock_p,
            ]), 0)
            self.assertEqual(cmp27.main([
                "--pkg", pkg_dir, "--nightly-exe", m_cpu, "--out", out_d,
                "--phase", "cpu", "--cpus", "6,7", "--nightly-threads", "1", "--cpu-repeat-basins", str(n_rep),
            ]), 0)
            self.assertEqual(cmp27.main(["--pkg", pkg_dir, "--out", out_d, "--phase", "score"]), 0)
            rpath = os.path.join(out_d, "report.json")
            cman = ev.load_strict(os.path.join(out_d, "raw_cpu_sha256.json"))
            self.assertEqual(cman["cpu_repeat_requested"], n_rep)
            self.assertIsNone(cman["cpu_repeat_stop_at"])
            clean_rep = ev.load_strict(rpath)
            self.assertEqual(cman["cpu_repeat_sha256"], cmp27._canonical_json_sha256(clean_rep["cpu_repeat"]))

            # Deleting the entire cpu_repeat key -> score rc=1
            rep_del = copy.deepcopy(clean_rep)
            del rep_del["cpu_repeat"]
            ev.atomic_dump_json(rep_del, rpath, indent=2)
            self.assertEqual(cmp27.main(["--pkg", pkg_dir, "--out", out_d, "--phase", "score"]), 1)
            self.assertEqual(ev.load_strict(rpath)["summary"]["overall_verdict"], "FAIL")

            # Replacing cpu_repeat with empty {} -> score rc=1
            rep_empty = copy.deepcopy(clean_rep)
            rep_empty["cpu_repeat"] = {}
            ev.atomic_dump_json(rep_empty, rpath, indent=2)
            self.assertEqual(cmp27.main(["--pkg", pkg_dir, "--out", out_d, "--phase", "score"]), 1)
            self.assertEqual(ev.load_strict(rpath)["summary"]["overall_verdict"], "FAIL")

    def _setup_completed_1rep_run(self, tag):
        lock_p = os.path.join(self.td, f"{tag}.lock")
        pkg_dir = self._make_valid_pkg(f"pkg_{tag}")
        m_gpu = self._make_mock_exe(f"m_gpu_{tag}.py", True)
        m_cpu = self._make_mock_exe(f"m_cpu_{tag}.py", False)
        out_d = os.path.join(self.td, f"out_{tag}")
        self.assertEqual(cmp27.main([
            "--pkg", pkg_dir, "--swangpu", m_gpu, "--out", out_d, "--phase", "gpu", "--gpu-lock", lock_p,
        ]), 0)
        self.assertEqual(cmp27.main([
            "--pkg", pkg_dir, "--nightly-exe", m_cpu, "--out", out_d,
            "--phase", "cpu", "--cpus", "6,7", "--nightly-threads", "1", "--cpu-repeat-basins", "1",
        ]), 0)
        self.assertEqual(cmp27.main(["--pkg", pkg_dir, "--out", out_d, "--phase", "score"]), 0)
        rpath = os.path.join(out_d, "report.json")
        mpath = os.path.join(out_d, "raw_cpu_sha256.json")
        return pkg_dir, out_d, rpath, mpath, ev.load_strict(rpath), ev.load_strict(mpath)

    def test_b2_pass10_manifest_omitted_cpu_repeat_stop_at_fails_score(self):
        # Pass-9 exact probe 1: delete cpu_repeat_stop_at from manifest + refresh report manifest hash -> score rc=1!
        pkg_dir, out_d, rpath, mpath, clean_rep, clean_man = self._setup_completed_1rep_run("p10_man_stop")
        man_t = copy.deepcopy(clean_man)
        del man_t["cpu_repeat_stop_at"]
        ev.atomic_dump_json(man_t, mpath, indent=2)
        rep_t = copy.deepcopy(clean_rep)
        rep_t["identity"]["raw_cpu_manifest_sha256"] = ev.sha256_file(mpath)
        ev.atomic_dump_json(rep_t, rpath, indent=2)
        self.assertEqual(cmp27.main(["--pkg", pkg_dir, "--out", out_d, "--phase", "score"]), 1)
        res = ev.load_strict(rpath)
        self.assertEqual(res["summary"]["overall_verdict"], "FAIL")
        self.assertTrue(any("cpu_repeat_stop_at" in e for e in res["summary"]["cpu_repeat_errors"]))

    def test_b2_pass10_report_omitted_stop_at_or_stopped_reason_fails_score(self):
        # Pass-9 exact probe 2: delete cpu_repeat.stop_at (or stopped_reason) + refresh BOTH hashes -> score rc=1!
        pkg_dir, out_d, rpath, mpath, clean_rep, clean_man = self._setup_completed_1rep_run("p10_rep_stop")
        for drop_key in ("stop_at", "stopped_reason"):
            rep_t = copy.deepcopy(clean_rep)
            del rep_t["cpu_repeat"][drop_key]
            man_t = copy.deepcopy(clean_man)
            man_t["cpu_repeat_sha256"] = cmp27._canonical_json_sha256(rep_t["cpu_repeat"])
            ev.atomic_dump_json(man_t, mpath, indent=2)
            rep_t["identity"]["raw_cpu_manifest_sha256"] = ev.sha256_file(mpath)
            ev.atomic_dump_json(rep_t, rpath, indent=2)
            self.assertEqual(
                cmp27.main(["--pkg", pkg_dir, "--out", out_d, "--phase", "score"]), 1,
                msg=f"omitting cpu_repeat.{drop_key} must fail score",
            )
            self.assertEqual(ev.load_strict(rpath)["summary"]["overall_verdict"], "FAIL")

    def test_b2_pass10_bool_for_int_repeat_counts_fails_score(self):
        # Pass-9 exact probe 3: True == 1 must NEVER pass exact-int checks after refreshing hashes!
        pkg_dir, out_d, rpath, mpath, clean_rep, clean_man = self._setup_completed_1rep_run("p10_bool_int")
        for field in ("requested_basins", "requested", "completed"):
            rep_t = copy.deepcopy(clean_rep)
            rep_t["cpu_repeat"][field] = True
            man_t = copy.deepcopy(clean_man)
            man_t["cpu_repeat_sha256"] = cmp27._canonical_json_sha256(rep_t["cpu_repeat"])
            ev.atomic_dump_json(man_t, mpath, indent=2)
            rep_t["identity"]["raw_cpu_manifest_sha256"] = ev.sha256_file(mpath)
            ev.atomic_dump_json(rep_t, rpath, indent=2)
            self.assertEqual(
                cmp27.main(["--pkg", pkg_dir, "--out", out_d, "--phase", "score"]), 1,
                msg=f"cpu_repeat.{field}=True must fail score",
            )
            self.assertEqual(ev.load_strict(rpath)["summary"]["overall_verdict"], "FAIL")

        # Also manifest cpu_repeat_requested=True with refreshed manifest hash -> score rc=1!
        man_b = copy.deepcopy(clean_man)
        man_b["cpu_repeat_requested"] = True
        ev.atomic_dump_json(man_b, mpath, indent=2)
        rep_b = copy.deepcopy(clean_rep)
        rep_b["identity"]["raw_cpu_manifest_sha256"] = ev.sha256_file(mpath)
        ev.atomic_dump_json(rep_b, rpath, indent=2)
        self.assertEqual(cmp27.main(["--pkg", pkg_dir, "--out", out_d, "--phase", "score"]), 1)
        self.assertEqual(ev.load_strict(rpath)["summary"]["overall_verdict"], "FAIL")

    def test_b4_commit_tmp_swap_leftover_over_1gib_fails_gpu_and_score(self):
        pkg_dir = self._make_valid_pkg("pkg_b4_ctmp")
        lock_path = os.path.join(self.td, "b4_ctmp.lock")
        m_gpu = self._make_mock_exe("m_gpu_ctmp.py", True)
        m_cpu = self._make_mock_exe("m_cpu_ctmp.py", False)
        out_dir = os.path.join(self.td, "out_b4_ctmp")
        self.assertEqual(cmp27.main([
            "--pkg", pkg_dir, "--swangpu", m_gpu, "--out", out_dir,
            "--phase", "gpu", "--gpu-lock", lock_path,
        ]), 0)
        self.assertEqual(cmp27.main([
            "--pkg", pkg_dir, "--nightly-exe", m_cpu, "--out", out_dir,
            "--phase", "cpu", "--cpus", "6,7", "--nightly-threads", "1", "--cpu-repeat-basins", "0",
        ]), 0)

        # Pass-3 critic exact probe: sparse 1 GiB + 1 B leftover at out/_commit_tmp/.swg_commit_*.old/
        old_swap = os.path.join(out_dir, "_commit_tmp", ".swg_commit_b1_no_dissurf_99999_1.old")
        os.makedirs(old_swap)
        huge_f = os.path.join(old_swap, "child.mat")
        with open(huge_f, "wb") as f:
            f.truncate(cmp27.HARD_RAW_GPU_MAX_BYTES + 1)

        with self.assertRaises(cmp27.CompareError) as cm_s:
            cmp27.main(["--pkg", pkg_dir, "--out", out_dir, "--phase", "score"])
        self.assertIn("cap", str(cm_s.exception).lower())
        with self.assertRaises(cmp27.CompareError) as cm_g:
            cmp27.main([
                "--pkg", pkg_dir, "--swangpu", m_gpu, "--out", out_dir,
                "--phase", "gpu", "--gpu-lock", lock_path,
            ])
        self.assertIn("cap", str(cm_g.exception).lower())

        # Even a small 64-byte unrecovered leftover in _commit_tmp MUST fail closed!
        with open(huge_f, "wb") as f:
            f.write(b"\x00" * 64)
        with self.assertRaises(cmp27.CompareError):
            cmp27.main(["--pkg", pkg_dir, "--out", out_dir, "--phase", "score"])

        shutil.rmtree(os.path.join(out_dir, "_commit_tmp"))
        self.assertEqual(cmp27.main(["--pkg", pkg_dir, "--out", out_dir, "--phase", "score"]), 0)

    def test_b4_pre_hardlinked_summary_md_tmp_leaves_pkg_untouched(self):
        pkg_dir = self._make_valid_pkg("pkg_b4_hlink")
        pkg_bot = os.path.join(pkg_dir, "basins", "b1", "bottom.bot")
        bot_sha_before = ev.sha256_file(pkg_bot)
        lock_path = os.path.join(self.td, "b4_hlink.lock")
        m_gpu = self._make_mock_exe("m_gpu_hlink.py", True)
        m_cpu = self._make_mock_exe("m_cpu_hlink.py", False)
        out_dir = os.path.join(self.td, "out_b4_hlink")
        self.assertEqual(cmp27.main([
            "--pkg", pkg_dir, "--swangpu", m_gpu, "--out", out_dir,
            "--phase", "gpu", "--gpu-lock", lock_path,
        ]), 0)
        self.assertEqual(cmp27.main([
            "--pkg", pkg_dir, "--nightly-exe", m_cpu, "--out", out_dir,
            "--phase", "cpu", "--cpus", "6,7", "--nightly-threads", "1", "--cpu-repeat-basins", "0",
        ]), 0)

        # Pass-3 critic exact probe: hard link summary.md.tmp -> package input before --phase score!
        os.link(pkg_bot, os.path.join(out_dir, "summary.md.tmp"))
        self.assertEqual(cmp27.main(["--pkg", pkg_dir, "--out", out_dir, "--phase", "score"]), 0)
        self.assertTrue(os.path.isfile(os.path.join(out_dir, "summary.md")))
        # Hard-linked package input MUST remain 100% untouched!
        self.assertEqual(ev.sha256_file(pkg_bot), bot_sha_before)

    def test_b5_console_read_and_telemetry_join_strictly_after_gpu_flock_release(self):
        pkg_dir = self._make_valid_pkg("pkg_b5_postlock")
        lock_path = os.path.join(self.td, "b5_postlock.lock")
        m_gpu = self._make_mock_exe("m_gpu_postlock.py", True)
        out_dir = os.path.join(self.td, "out_b5_postlock")

        orig_read_console = cmp27.read_console_tail
        orig_flock = fcntl.flock
        lock_held = [False]
        release_utc = [None]
        console_reads_under_lock = []

        def _slow_read_console(cpath, max_bytes=2000):
            console_reads_under_lock.append(lock_held[0])
            time.sleep(0.35)
            return orig_read_console(cpath, max_bytes=max_bytes)

        def _slow_vram_sample():
            time.sleep(0.35)
            return 512.0

        def _tracked_flock(fd, op):
            r = orig_flock(fd, op)
            if op & fcntl.LOCK_EX:
                lock_held[0] = True
            elif op & fcntl.LOCK_UN:
                lock_held[0] = False
                release_utc[0] = cmp27.utc_now()
            return r

        # Total post-exit latency (0.35s console read + 0.35s VRAM join = 0.70s) EXCEEDS deadline window (0.65s),
        # so flock ONLY releases before cutoff if BOTH console read AND telemetry join run strictly AFTER unlock!
        with mock.patch.object(cmp27, "DEADLINE_RESERVE_S", 0.3), \
             mock.patch.object(cmp27, "read_console_tail", side_effect=_slow_read_console), \
             mock.patch.object(cmp27, "sample_nvidia_smi_mem_mib", side_effect=_slow_vram_sample), \
             mock.patch.object(cmp27.fcntl, "flock", side_effect=_tracked_flock):
            dl = cmp27.utc_now() + datetime.timedelta(seconds=0.85)
            rc = cmp27.main([
                "--pkg", pkg_dir, "--swangpu", m_gpu, "--out", out_dir,
                "--phase", "gpu", "--gpu-lock", lock_path,
                "--gpu-deadline-utc", dl.isoformat(),
            ])

        self.assertEqual(rc, 0)
        self.assertIsNotNone(release_utc[0])
        self.assertLess(release_utc[0], dl, "GPU flock must be released STRICTLY BEFORE cutoff")
        self.assertEqual(len(console_reads_under_lock), 2)
        self.assertFalse(any(console_reads_under_lock), f"console read ran under GPU flock: {console_reads_under_lock}")
        rep = ev.load_strict(os.path.join(out_dir, "report.json"))
        self.assertEqual(rep["basins"]["b1"]["gpu"]["with_dissurf"]["peak_vram_mib"], 512.0)

    def test_l0505_end_to_end_ssurf_wet_neg_pass_and_1ulp_fail(self):
        """End-to-end --phase all proof: medano-like bit-identical wet_neg=6 -> rc=0 PASS; 1-ULP diff -> rc=1 FAIL."""
        pkg_dir = self._make_valid_pkg("pkg_l0505", basins=("medano",))
        lock_p = os.path.join(self.td, "l0505.lock")
        med_ov = {
            200: -2.0e-6,
            201: -5.5e-6,
            202: -1.2e-5,
            203: -4.7e-5,
            204: -1.42e-4,
            205: -3.1e-4,
        }
        m_gpu_ok = self._make_mock_exe("m_gpu_med_ok.py", True, ssurf_override=med_ov)
        m_cpu_ok = self._make_mock_exe("m_cpu_med_ok.py", False, ssurf_override=med_ov)
        out_ok = os.path.join(self.td, "out_med_ok")
        rc_ok = cmp27.main([
            "--pkg", pkg_dir, "--swangpu", m_gpu_ok, "--nightly-exe", m_cpu_ok,
            "--out", out_ok, "--phase", "all", "--gpu-lock", lock_p,
            "--cpus", "4,5", "--nightly-threads", "1", "--cpu-repeat-basins", "0",
        ])
        self.assertEqual(rc_ok, 0)
        rep_ok = ev.load_strict(os.path.join(out_ok, "report.json"))
        self.assertEqual(rep_ok["summary"]["overall_verdict"], "PASS (bitgleich)")
        sf_ok = rep_ok["basins"]["medano"]["modes"]["with_dissurf"]["mat_results"]["child.mat"]["fields"]["Ssurf"]
        self.assertIs(sf_ok["pass"], True)
        self.assertEqual(sf_ok["wet_neg"], 6)
        self.assertEqual(sf_ok["wet_neg_cpu"], 6)
        self.assertEqual(sf_ok["wet_neg_unmatched"], 0)
        with open(os.path.join(out_ok, "summary.md"), encoding="utf-8") as f:
            sm_ok = f.read()
        self.assertIn("6/6/0", sm_ok)
        self.assertIn("wet_neg=6 wet_neg_cpu=6 wet_neg_unmatched=0", sm_ok)

        # Mutate 1 of the 6 negative wet cells by 1 ULP on GPU -> rc=1 FAIL, wet_neg_unmatched=1!
        med_1ulp = dict(med_ov)
        med_1ulp[200] = cmp27.nextafter_f32(-2.0e-6, 1)
        m_gpu_bad = self._make_mock_exe("m_gpu_med_1ulp.py", True, ssurf_override=med_1ulp)
        out_bad = os.path.join(self.td, "out_med_bad")
        rc_bad = cmp27.main([
            "--pkg", pkg_dir, "--swangpu", m_gpu_bad, "--nightly-exe", m_cpu_ok,
            "--out", out_bad, "--phase", "all", "--gpu-lock", lock_p,
            "--cpus", "4,5", "--nightly-threads", "1", "--cpu-repeat-basins", "0",
        ])
        self.assertEqual(rc_bad, 1)
        rep_bad = ev.load_strict(os.path.join(out_bad, "report.json"))
        self.assertEqual(rep_bad["summary"]["overall_verdict"], "FAIL")
        sf_bad = rep_bad["basins"]["medano"]["modes"]["with_dissurf"]["mat_results"]["child.mat"]["fields"]["Ssurf"]
        self.assertIs(sf_bad["pass"], False)
        self.assertEqual(sf_bad["wet_neg"], 6)
        self.assertEqual(sf_bad["wet_neg_cpu"], 6)
        self.assertEqual(sf_bad["wet_neg_unmatched"], 1)
        with open(os.path.join(out_bad, "summary.md"), encoding="utf-8") as f:
            sm_bad = f.read()
        self.assertIn("6/6/1", sm_bad)
        self.assertIn("wet_neg_unmatched=1", sm_bad)

    def test_selftest_cli_flag_fast(self):
        t0 = time.perf_counter()
        cp = subprocess.run(
            [sys.executable, "-I", "-B", "-W", "error", os.path.join(ROOT, "scripts", "compare_27basins_1h.py"), "--selftest"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        wall = time.perf_counter() - t0
        self.assertEqual(cp.returncode, 0, f"stderr={cp.stderr}")
        self.assertIn("PASS", cp.stdout)
        self.assertLess(wall, 5.0)


if __name__ == "__main__":
    unittest.main()
