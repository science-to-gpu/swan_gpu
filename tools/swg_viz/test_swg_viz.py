"""Self-contained unittest suite for tools/swg_viz (pure Python 3 stdlib only)."""

import base64
import json
import math
import os
import struct
import sys
import tempfile
import unittest
import zlib

_TOOLS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

from swg_viz import G_ACCEL, GRAV_SWAN_DEFAULT, RHO_SWAN_DEFAULT, SCHEMA_VERSION  # noqa: E402
from swg_viz.__main__ import main as cli_main  # noqa: E402
from swg_viz.export import (  # noqa: E402
    TEXEL_CENTER_UV_MAPPING,
    compute_bed_slope,
    compute_dtheta_deg,
    encode_quant,
    export_swg_viz,
    parse_case_spec,
    parse_swan_input,
    read_bottom,
    read_mat5,
    read_spc2d,
    resample_angle_deg,
)
from swg_viz.validate import (  # noqa: E402
    decode_png_filter0,
    decode_quant,
    load_strict_json_file,
    validate_png_bytes,
    validate_swg_viz,
)


def _pack_mat5_elem(dtype: int, payload: bytes, endian: str = "<", small: bool = False) -> bytes:
    n = len(payload)
    if small and n <= 4:
        tag0 = (n << 16) | (dtype & 0xFFFF)
        return struct.pack(endian + "I", tag0) + payload + b"\x00" * (4 - n)
    pad = (8 - (n % 8)) % 8
    return struct.pack(endian + "2I", dtype, n) + payload + b"\x00" * pad


def _pack_mat5_matrix(
    name: str,
    grid: list[list[float]],
    *,
    endian: str = "<",
    elem_type: int = 7,
    mx_class: int = 7,
    compressed: bool = False,
    small_name: bool = False,
) -> bytes:
    """Build a valid MATLAB Level-5 miMATRIX (or miCOMPRESSED) element."""
    ny = len(grid)
    nx = len(grid[0])
    fmt_map = {1: "b", 2: "B", 3: "h", 4: "H", 5: "i", 6: "I", 7: "f", 9: "d"}
    fmt = fmt_map[elem_type]
    flat_col = [grid[j][i] for i in range(nx) for j in range(ny)]
    if fmt in ("b", "B", "h", "H", "i", "I"):
        flat_col = [int(round(v)) for v in flat_col]

    flags = _pack_mat5_elem(6, struct.pack(endian + "2I", mx_class, 0), endian=endian)
    dims = _pack_mat5_elem(5, struct.pack(endian + "2i", ny, nx), endian=endian)
    name_b = name.encode("ascii")
    name_el = _pack_mat5_elem(1, name_b, endian=endian, small=(small_name and len(name_b) <= 4))
    real_el = _pack_mat5_elem(elem_type, struct.pack(endian + f"{len(flat_col)}{fmt}", *flat_col), endian=endian)
    mat_elem = _pack_mat5_elem(14, flags + dims + name_el + real_el, endian=endian)
    if compressed:
        comp = zlib.compress(mat_elem)
        return struct.pack(endian + "2I", 15, len(comp)) + comp
    return mat_elem


def _write_mat5_file(path: str, elements: list[bytes], endian: str = "<") -> None:
    desc = b"MATLAB 5.0 MAT-file, Platform: generic"
    header = desc.ljust(116, b" ") + b"\x00" * 8
    ver = struct.pack(endian + "H", 0x0100)
    endi = b"IM" if endian == "<" else b"MI"
    with open(path, "wb") as f:
        f.write(header + ver + endi)
        for el in elements:
            f.write(el)


def _make_xy_grids(nx: int, ny: int, dx: float, dy: float, x0: float = 0.0, y0: float = 0.0):
    xp = [[x0 + i * dx for i in range(nx)] for _ in range(ny)]
    yp = [[y0 + j * dy for i in range(nx)] for j in range(ny)]
    return xp, yp


def _write_spec2d(
    path: str,
    *,
    freq_kw: str = "AFREQ",
    dir_kw: str = "NDIR",
    freqs: list[float],
    dirs: list[float],
    locations: list[tuple[float, float]],
    time_blocks: list[tuple[str | None, list[tuple[str, float, list[list[int | float | str]]]]]],
    quantity: str = "VaDens",
    units: str = "m2/Hz/degr",
    exc_str: str = "-0.9900E+02",
) -> None:
    lines = ["SWAN   1                                Swan standard spectral file, version"]
    time_coded = time_blocks[0][0] is not None
    if time_coded:
        lines += ["TIME                                    time-dependent data", "     1"]
    lines += ["LOCATIONS", f"  {len(locations)}"]
    for x, y in locations:
        lines.append(f"  {x:.4f}  {y:.4f}")
    lines += [freq_kw, f"  {len(freqs)}"]
    for fr in freqs:
        lines.append(f"  {fr:.6f}")
    lines += [dir_kw, f"  {len(dirs)}"]
    for dr in dirs:
        lines.append(f"  {dr:.4f}")
    lines += ["QUANT", "     1", quantity, units, f"   {exc_str}"]

    for ts, loc_records in time_blocks:
        if ts is not None:
            lines.append(f"{ts}                         date and time")
        for kind, fac, mat in loc_records:
            if kind == "FACTOR":
                lines.append("FACTOR")
                lines.append(f"  {fac:.8E}")
                for row in mat:
                    toks = [v if type(v) is str else f"{v:5d}" if type(v) is int else f"{v}" for v in row]
                    lines.append(" ".join(toks))
            else:
                lines.append(kind)
    with open(path, "w", encoding="ascii", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


class TestSwgViz(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory(prefix="swg_viz_test_")
        self.tmp = self._td.name

    def tearDown(self) -> None:
        self._td.cleanup()

    def _build_full_synthetic_case(self, tag: str = "base"):
        nx, ny = 4, 3
        xp, yp = _make_xy_grids(nx, ny, 10.0, 10.0)
        bot = [[5.0 + 2.0 * j + 1.0 * i for i in range(nx)] for j in range(ny)]
        hs = [[1.0 + 0.5 * j + 0.2 * i for i in range(nx)] for j in range(ny)]
        tp = [[8.0 + 0.4 * j + 0.3 * i for i in range(nx)] for j in range(ny)]
        wdir = [[359.0 if i < 2 else 1.0 for i in range(nx)] for _ in range(ny)]
        dspr = [[20.0 + i for i in range(nx)] for _ in range(ny)]
        qb = [[0.25 for _ in range(nx)] for _ in range(ny)]
        ssurf = [[0.004 for _ in range(nx)] for _ in range(ny)]
        ubot = [[0.75 for _ in range(nx)] for _ in range(ny)]

        mat_p = os.path.join(self.tmp, f"{tag}.mat")
        _write_mat5_file(
            mat_p,
            [
                _pack_mat5_matrix("Xp", xp),
                _pack_mat5_matrix("Yp", yp),
                _pack_mat5_matrix("Botlev", bot),
                _pack_mat5_matrix("Hsig", hs),
                _pack_mat5_matrix("RTpeak", tp),
                _pack_mat5_matrix("Dir", wdir),
                _pack_mat5_matrix("Dspr", dspr),
                _pack_mat5_matrix("Qb", qb),
                _pack_mat5_matrix("Ssurf", ssurf),
                _pack_mat5_matrix("Ubot", ubot),
            ],
        )
        spc_p = os.path.join(self.tmp, f"{tag}.spc")
        _write_spec2d(
            spc_p,
            freqs=[0.05, 0.10, 0.20],
            dirs=[0.0, 90.0, 180.0, 270.0],
            locations=[(0.0, 0.0)],
            time_blocks=[(None, [("FACTOR", 1.0e-4, [[10, 20, 10, 10], [10, 100, 10, 10], [10, 10, 10, 10]])])],
        )
        return mat_p, spc_p, nx, ny, hs

    def test_mat5_variants_endian_compressed_and_dtypes(self) -> None:
        g_a = [[1.25, 2.5, 3.75], [4.0, 5.5, 6.25]]  # ny=2, nx=3
        g_b = [[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]]

        p_le = os.path.join(self.tmp, "le.mat")
        char_flags = _pack_mat5_elem(6, struct.pack("<2I", 4, 0), endian="<")
        char_dims = _pack_mat5_elem(5, struct.pack("<2i", 1, 4), endian="<")
        char_name = _pack_mat5_elem(1, b"Meta", endian="<", small=True)
        char_data = _pack_mat5_elem(4, struct.pack("<4H", 65, 66, 67, 68), endian="<")
        char_el = _pack_mat5_elem(14, char_flags + char_dims + char_name + char_data, endian="<")
        _write_mat5_file(
            p_le,
            [
                char_el,
                _pack_mat5_matrix("Hsig", g_a, endian="<", elem_type=7, mx_class=7, small_name=True),
                _pack_mat5_matrix("Depth", g_b, endian="<", elem_type=9, mx_class=6),
            ],
            endian="<",
        )
        m_le = read_mat5(p_le)
        self.assertEqual(set(m_le.keys()), {"Hsig", "Depth"})
        for j in range(2):
            for i in range(3):
                self.assertAlmostEqual(m_le["Hsig"][j][i], g_a[j][i], places=5)
                self.assertAlmostEqual(m_le["Depth"][j][i], g_b[j][i], places=10)

        p_comp = os.path.join(self.tmp, "comp.mat")
        _write_mat5_file(
            p_comp,
            [
                _pack_mat5_matrix("Hsig", g_a, endian="<", elem_type=9, mx_class=6, compressed=True, small_name=True),
                _pack_mat5_matrix("IntGrid", g_b, endian="<", elem_type=5, mx_class=12, compressed=True),
            ],
            endian="<",
        )
        m_comp = read_mat5(p_comp)
        self.assertEqual(m_comp["Hsig"], g_a)
        self.assertEqual(m_comp["IntGrid"], g_b)

        p_be = os.path.join(self.tmp, "be.mat")
        _write_mat5_file(
            p_be,
            [
                _pack_mat5_matrix("Dir", g_a, endian=">", elem_type=7, mx_class=7, compressed=False, small_name=True),
                _pack_mat5_matrix("Depth", g_b, endian=">", elem_type=9, mx_class=6, compressed=True),
            ],
            endian=">",
        )
        m_be = read_mat5(p_be)
        for j in range(2):
            for i in range(3):
                self.assertAlmostEqual(m_be["Dir"][j][i], g_a[j][i], places=5)
                self.assertAlmostEqual(m_be["Depth"][j][i], g_b[j][i], places=10)

    def test_nonstationary_multiframe_auto_expand_and_select(self) -> None:
        nx, ny = 5, 4
        xp, yp = _make_xy_grids(nx, ny, 10.0, 10.0)
        bot = [[5.0 + 0.5 * i for i in range(nx)] for _ in range(ny)]
        hs1 = [[1.2 for _ in range(nx)] for _ in range(ny)]
        hs2 = [[2.4 for _ in range(nx)] for _ in range(ny)]
        wx1 = [[6.0 for _ in range(nx)] for _ in range(ny)]
        wy1 = [[8.0 for _ in range(nx)] for _ in range(ny)]

        mat_p = os.path.join(self.tmp, "nstat.mat")
        _write_mat5_file(
            mat_p,
            [
                _pack_mat5_matrix("Xp", xp),
                _pack_mat5_matrix("Yp", yp),
                _pack_mat5_matrix("Botlev", bot),
                _pack_mat5_matrix("Hsig_20250101_000000", hs1),
                _pack_mat5_matrix("Windv_x_20250101_000000", wx1),
                _pack_mat5_matrix("Windv_y_20250101_000000", wy1),
                _pack_mat5_matrix("Hsig_20250101_010000", hs2),
            ],
        )

        out_all = os.path.join(self.tmp, "nstat_all.json")
        payload = export_swg_viz([{"mat": mat_p, "id": "storm"}], out_all)
        self.assertEqual(len(payload["scenarios"]), 2)
        self.assertEqual(payload["scenarios"][0]["timestamp"], "20250101_000000")
        self.assertEqual(payload["scenarios"][1]["timestamp"], "20250101_010000")
        self.assertAlmostEqual(payload["scenarios"][0]["summary"]["hs_max_m"], 1.2, places=3)
        self.assertAlmostEqual(payload["scenarios"][1]["summary"]["hs_max_m"], 2.4, places=3)
        self.assertAlmostEqual(payload["scenarios"][0]["wind"]["speed_ms"], 10.0, places=3)
        ok, errs, _ = validate_swg_viz(out_all)
        self.assertTrue(ok, f"Unexpected validation errors: {errs}")

        out_one = os.path.join(self.tmp, "nstat_one.json")
        p1 = export_swg_viz([{"mat": mat_p, "frame": "20250101_010000"}], out_one)
        self.assertEqual(len(p1["scenarios"]), 1)
        self.assertAlmostEqual(p1["scenarios"][0]["summary"]["hs_max_m"], 2.4, places=3)

        out_idx = os.path.join(self.tmp, "nstat_idx.json")
        p0 = export_swg_viz([{"mat": mat_p, "frame": "0"}], out_idx)
        self.assertEqual(len(p0["scenarios"]), 1)
        self.assertAlmostEqual(p0["scenarios"][0]["summary"]["hs_max_m"], 1.2, places=3)

    def test_geometry_inference_sources_and_fail_closed(self) -> None:
        nx, ny = 5, 4
        hs = [[1.0 for _ in range(nx)] for _ in range(ny)]
        dep = [[10.0 for _ in range(nx)] for _ in range(ny)]

        mat_nogeom = os.path.join(self.tmp, "nogeom.mat")
        _write_mat5_file(mat_nogeom, [_pack_mat5_matrix("Depth", dep), _pack_mat5_matrix("Hsig", hs)])
        # Without Xp/Yp and without --input, export MUST fail closed on orientation!
        with self.assertRaisesRegex(ValueError, "no --input"):
            export_swg_viz([{"mat": mat_nogeom}], os.path.join(self.tmp, "fail.json"))
        with self.assertRaisesRegex(ValueError, "no --input"):
            export_swg_viz([{"mat": mat_nogeom}], os.path.join(self.tmp, "fail_cli.json"), dx=20.0, dy=25.0)

        # CLI geometry inference when INPUT confirms BLOCK LAYOUT 3 (no CGRID in INPUT)
        inp_blk_only = os.path.join(self.tmp, "INPUT_blk_only")
        with open(inp_blk_only, "w", encoding="ascii") as f:
            f.write("BLOCK 'COMPGRID' NOHEAD 'nogeom.mat' LAYOUT 3 DEP HSIGN\n")
        with self.assertRaisesRegex(ValueError, "Cannot determine grid spacing"):
            export_swg_viz([{"mat": mat_nogeom, "input": inp_blk_only}], os.path.join(self.tmp, "fail_nosp.json"))
        out_cli = os.path.join(self.tmp, "cli_geom.json")
        p_cli = export_swg_viz(
            [{"mat": mat_nogeom, "input": inp_blk_only}],
            out_cli,
            dx=20.0,
            dy=25.0,
            x0=100.0,
            y0=200.0,
        )
        self.assertEqual(p_cli["metadata"]["geometry_source"], "cli")
        self.assertAlmostEqual(p_cli["grid"]["lx_m"], 80.0, places=5)
        self.assertAlmostEqual(p_cli["grid"]["ly_m"], 75.0, places=5)
        self.assertAlmostEqual(p_cli["grid"]["x0_m"], 100.0, places=5)
        self.assertAlmostEqual(p_cli["grid"]["y0_m"], 200.0, places=5)

        # BLOCK-less INPUT without Xp/Yp -> MUST fail closed
        inp_noblk = os.path.join(self.tmp, "INPUT_noblk")
        with open(inp_noblk, "w", encoding="ascii") as f:
            f.write(
                "$ Synthetic SWAN INPUT without BLOCK\n"
                "SET LEVEL 0.45 DEPMIN 0.08 NAUTICAL\n"
                "CGRID REG 50.0 60.0 0.0 400.0 300.0 4 3 CIRCLE 36 0.05 1.0 24\n"
            )
        with self.assertRaisesRegex(ValueError, "no BLOCK directives"):
            export_swg_viz([{"mat": mat_nogeom, "input": inp_noblk}], os.path.join(self.tmp, "fail_noblk.json"))

        # INPUT with CGRID + matching BLOCK LAYOUT 3 -> PASSES
        inp_p = os.path.join(self.tmp, "INPUT")
        with open(inp_p, "w", encoding="ascii") as f:
            f.write(
                "$ Synthetic SWAN INPUT\n"
                "SET LEVEL 0.45 DEPMIN 0.08 NAUTICAL\n"
                "CGRID REG 50.0 60.0 0.0 400.0 300.0 4 3 CIRCLE 36 0.05 1.0 24\n"
                "BLOCK 'COMPGRID' NOHEAD 'nogeom.mat' LAYOUT 3 DEP HSIGN\n"
            )
        meta = parse_swan_input(inp_p)
        self.assertAlmostEqual(meta["wlev_m"], 0.45, places=6)
        self.assertAlmostEqual(meta["depmin_m"], 0.08, places=6)
        self.assertEqual(meta["dir_convention"], "NAUTICAL")

        out_inp = os.path.join(self.tmp, "inp_geom.json")
        p_inp = export_swg_viz([{"mat": mat_nogeom, "input": inp_p}], out_inp)
        self.assertEqual(p_inp["metadata"]["geometry_source"], "input_cgrid")
        self.assertEqual(p_inp["conventions"]["dir_convention"], "NAUTICAL")
        self.assertAlmostEqual(p_inp["grid"]["dx_m"], 100.0, places=5)
        self.assertAlmostEqual(p_inp["grid"]["dy_m"], 100.0, places=5)
        self.assertAlmostEqual(p_inp["scenarios"][0]["wlev_m"], 0.45, places=6)

    def test_bottom_idla_variants_and_depth_minus_wlev_fallback(self) -> None:
        nx, ny = 4, 3
        true_bot = [
            [1.0, 2.0, 3.0, -999.0],
            [4.0, 5.0, 6.0, -999.0],
            [7.0, 8.0, 9.0, -999.0],
        ]
        bot4_p = os.path.join(self.tmp, "bot4.bot")
        with open(bot4_p, "w", encoding="ascii") as f:
            for row in true_bot:
                f.write(" ".join(f"{v:.1f}" for v in row) + "\n")
        bot1_p = os.path.join(self.tmp, "bot1.bot")
        with open(bot1_p, "w", encoding="ascii") as f:
            for row in reversed(true_bot):
                f.write(" ".join(f"{v:.1f}" for v in row) + "\n")

        self.assertEqual(read_bottom(bot4_p, nx, ny, idla=4), true_bot)
        self.assertEqual(read_bottom(bot4_p, nx, ny, idla=3), true_bot)
        self.assertEqual(read_bottom(bot1_p, nx, ny, idla=1), true_bot)

        wlev = 0.5
        nan = float("nan")
        xp, yp = _make_xy_grids(nx, ny, 10.0, 10.0)
        dep = [[(true_bot[j][i] + wlev if true_bot[j][i] > -900.0 else nan) for i in range(nx)] for j in range(ny)]
        hs = [[(1.5 if true_bot[j][i] > -900.0 else nan) for i in range(nx)] for j in range(ny)]
        mat_p = os.path.join(self.tmp, "dep_only.mat")
        _write_mat5_file(
            mat_p,
            [
                _pack_mat5_matrix("Xp", xp),
                _pack_mat5_matrix("Yp", yp),
                _pack_mat5_matrix("Depth", dep),
                _pack_mat5_matrix("Hsig", hs),
            ],
        )

        out_fb = os.path.join(self.tmp, "fb.json")
        p_fb = export_swg_viz([{"mat": mat_p, "wlev": wlev}], out_fb, dx=10.0, dy=10.0)
        self.assertEqual(p_fb["metadata"]["bathymetry_source"], "mat_depth_minus_wlev")
        bot_dec = decode_quant(p_fb["static"]["bathymetry_m"], nx * ny)
        land_dec = decode_quant(p_fb["static"]["land_mask"], nx * ny)
        self.assertAlmostEqual(bot_dec[0], 1.0, places=3)
        self.assertAlmostEqual(bot_dec[2 * nx + 2], 9.0, places=3)
        self.assertGreater(land_dec[3], 0.5)

        bot_neg_p = os.path.join(self.tmp, "bot_neg.bot")
        with open(bot_neg_p, "w", encoding="ascii") as f:
            for row in reversed(true_bot):
                f.write(" ".join(f"{(-v if v > -900.0 else -999.0):.1f}" for v in row) + "\n")
        out_b1 = os.path.join(self.tmp, "b1.json")
        p_b1 = export_swg_viz(
            [{"mat": mat_p, "wlev": wlev}],
            out_b1,
            bottom_path=bot_neg_p,
            idla=1,
            exc_val=-999.0,
            bottom_fac=-1.0,
            dx=10.0,
            dy=10.0,
        )
        self.assertEqual(p_b1["metadata"]["bathymetry_source"], "bottom_file")
        bot_b1 = decode_quant(p_b1["static"]["bathymetry_m"], nx * ny)
        self.assertAlmostEqual(bot_b1[0], 1.0, places=3)
        self.assertAlmostEqual(bot_b1[2 * nx + 2], 9.0, places=3)

    def test_circular_angle_resampling_and_quantization_wrap(self) -> None:
        grid = [[359.0, 1.0], [359.0, 1.0]]
        valid = [[True, True], [True, True]]
        res = resample_angle_deg(grid, valid, 3, 3)
        mid = res[1 * 3 + 1]
        circ_err = min(mid, 360.0 - mid)
        self.assertLess(circ_err, 0.05, f"Midpoint angle across 359/1 wrapped wrong: {mid}")

        qobj = encode_quant([0.0, 180.0, 359.999, 359.5], "uint16", "deg_naut_from", 0.0, 360.0, wrap_period=True)
        dec = decode_quant(qobj, 4)
        for v in dec:
            self.assertGreaterEqual(v, 0.0)
            self.assertLess(v, 360.0)
        self.assertAlmostEqual(dec[2], 0.0, places=3)
        self.assertAlmostEqual(dec[3], 359.5, places=2)

    def test_analytical_bed_slope_and_iribarren(self) -> None:
        nx, ny = 5, 5
        dx, dy = 10.0, 10.0
        bot = [[2.0 + 0.05 * (i * dx) + 0.12 * (j * dy) for i in range(nx)] for j in range(ny)]
        valid = [[True] * nx for _ in range(ny)]
        slope = compute_bed_slope(bot, valid, dx, dy)
        self.assertAlmostEqual(slope[2][2], 0.13, places=10)

        hs = [[1.6 for _ in range(nx)] for _ in range(ny)]
        tp = [[10.0 for _ in range(nx)] for _ in range(ny)]
        hs[0][0] = 0.04
        tp[0][1] = 0.8
        xp, yp = _make_xy_grids(nx, ny, dx, dy)
        mat_p = os.path.join(self.tmp, "slope.mat")
        _write_mat5_file(
            mat_p,
            [
                _pack_mat5_matrix("Xp", xp),
                _pack_mat5_matrix("Yp", yp),
                _pack_mat5_matrix("Botlev", bot),
                _pack_mat5_matrix("Hsig", hs),
                _pack_mat5_matrix("RTpeak", tp),
            ],
        )
        out_p = os.path.join(self.tmp, "slope.json")
        payload = export_swg_viz([{"mat": mat_p}], out_p, dx=dx, dy=dy)
        xi_dec = decode_quant(payload["scenarios"][0]["fields"]["iribarren"], nx * ny)
        l0 = (G_ACCEL * 10.0 * 10.0) / (2.0 * math.pi)
        want_xi = 0.13 / math.sqrt(1.6 / l0)
        self.assertAlmostEqual(xi_dec[2 * nx + 2], want_xi, places=3)
        self.assertAlmostEqual(xi_dec[0], 0.0, places=5)
        self.assertAlmostEqual(xi_dec[1], 0.0, places=5)

    def test_spec2d_abs_rel_factor_zero_nodata_and_multitime(self) -> None:
        freqs = [0.05, 0.10, 0.15, 0.20]
        dirs = [0.0, 90.0, 180.0, 270.0]
        mat_const = [[100] * 4 for _ in range(4)]
        spc_abs = os.path.join(self.tmp, "abs.spc")
        _write_spec2d(
            spc_abs,
            freq_kw="AFREQ",
            dir_kw="NDIR",
            freqs=freqs,
            dirs=dirs,
            locations=[(10.0, 20.0), (30.0, 40.0), (50.0, 60.0)],
            time_blocks=[
                (
                    None,
                    [
                        ("NODATA", 0.0, []),
                        ("FACTOR", 1.0e-4, mat_const),
                        ("ZERO", 0.0, []),
                    ],
                )
            ],
        )
        with self.assertRaises(ValueError):
            read_spc2d(spc_abs, loc_idx=0)
        sp1 = read_spc2d(spc_abs, loc_idx=1)
        self.assertEqual(sp1["freq_type"], "ABS")
        self.assertEqual(sp1["dir_convention"], "NAUTICAL")
        self.assertAlmostEqual(sp1["hs_from_spec_m"], 4.0 * math.sqrt(0.54), places=3)
        sp2 = read_spc2d(spc_abs, loc_idx=2)
        self.assertEqual(sp2["hs_from_spec_m"], 0.0)

        mat_t0 = [[0, 0, 0, 0], [0, 200, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
        mat_t1 = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 400, 0], [0, 0, 0, 0]]
        spc_rel = os.path.join(self.tmp, "rel.spc")
        _write_spec2d(
            spc_rel,
            freq_kw="RFREQ",
            dir_kw="CDIR",
            freqs=freqs,
            dirs=dirs,
            locations=[(0.0, 0.0)],
            time_blocks=[
                ("20250101.000000", [("FACTOR", 1.0e-3, mat_t0)]),
                ("20250101.010000", [("FACTOR", 1.0e-3, mat_t1)]),
            ],
        )
        sp_t0 = read_spc2d(spc_rel, loc_idx=0, time_idx=0)
        sp_t1 = read_spc2d(spc_rel, loc_idx=0, time_idx=1)
        self.assertEqual(sp_t0["freq_type"], "REL")
        self.assertEqual(sp_t0["dir_convention"], "CARTESIAN")
        self.assertAlmostEqual(sp_t0["tp_from_spec_s"], 10.0, places=3)
        self.assertAlmostEqual(sp_t0["pk_dir_deg"], 90.0, places=2)
        self.assertAlmostEqual(sp_t1["tp_from_spec_s"], 1.0 / 0.15, places=2)
        self.assertAlmostEqual(sp_t1["pk_dir_deg"], 180.0, places=2)
        self.assertEqual(sp_t1["timestamp"], "20250101.010000")

    def test_textures_pack_roundtrip_north_up_and_cli_multicase(self) -> None:
        mat1, spc1, nx, ny, hs = self._build_full_synthetic_case("mc")
        out_json = os.path.join(self.tmp, "viz.json")
        tex_dir = os.path.join(self.tmp, "textures")
        rc = cli_main(
            [
                "export",
                "--case",
                f"mat={mat1},spec={spc1},id=case_a,label=Case A, Low Tide,wlev=-0.3",
                "--case",
                f"mat={mat1},id=case_b,label=Case B,wlev=0.4",
                "--out",
                out_json,
                "--textures-dir",
                tex_dir,
            ]
        )
        self.assertEqual(rc, 0)
        rc_val = cli_main(["validate", out_json, "--textures-dir", tex_dir])
        self.assertEqual(rc_val, 0)

        man = load_strict_json_file(os.path.join(tex_dir, "textures_manifest.json"))
        hs_info = man["scenarios"][0]["maps"]["hs"]
        hs_min = hs_info["channels"]["gray"]["min"]
        hs_max = hs_info["channels"]["gray"]["max"]
        with open(os.path.join(tex_dir, hs_info["file"]), "rb") as f:
            hs_png_rows = decode_png_filter0(f.read(), nx, ny, 16, 0)
        north_west = hs_min + (hs_png_rows[0][0] / 65535.0) * (hs_max - hs_min)
        south_west = hs_min + (hs_png_rows[ny - 1][0] / 65535.0) * (hs_max - hs_min)
        self.assertAlmostEqual(north_west, hs[ny - 1][0], places=3)
        self.assertAlmostEqual(south_west, hs[0][0], places=3)

        dir_info = man["scenarios"][0]["maps"]["dir_sincos"]
        with open(os.path.join(tex_dir, dir_info["file"]), "rb") as f:
            dir_rows = decode_png_filter0(f.read(), nx, ny, 16, 2)
        r0, g0, _ = dir_rows[ny - 1][0]
        ang0 = (math.degrees(math.atan2(2.0 * (r0 / 65535.0) - 1.0, 2.0 * (g0 / 65535.0) - 1.0)) + 360.0) % 360.0
        self.assertAlmostEqual(ang0, 359.0, places=2)

        parsed = parse_case_spec("mat=a.mat,label=Swell 2m, Low Tide,wlev=-0.5")
        self.assertEqual(parsed["label"], "Swell 2m, Low Tide")
        self.assertEqual(parsed["wlev"], -0.5)

    # ------------------------------------------------------------------ Pass-1 Critic A1..A10 Regressions

    def test_a1_texture_pack_binding_tamper(self) -> None:
        mat1, spc1, nx, ny, _ = self._build_full_synthetic_case("a1")
        out_json = os.path.join(self.tmp, "a1.json")
        tex_dir = os.path.join(self.tmp, "a1_tex")
        export_swg_viz([{"mat": mat1, "spec": spc1, "id": "s1"}], out_json, textures_dir=tex_dir)
        ok, errs, _ = validate_swg_viz(out_json, textures_dir=tex_dir)
        self.assertTrue(ok, f"Baseline A1 should pass: {errs}")

        man_p = os.path.join(tex_dir, "textures_manifest.json")
        orig_man = load_strict_json_file(man_p)

        def write_man(m: dict) -> None:
            with open(man_p, "w", encoding="utf-8") as f:
                json.dump(m, f, allow_nan=False)

        # A1-1: Shift manifest grid.x0_m by +100 m -> MUST FAIL
        m1 = load_strict_json_file(man_p)
        m1["grid"]["x0_m"] = m1["grid"]["x0_m"] + 100.0
        write_man(m1)
        ok, errs, _ = validate_swg_viz(out_json, textures_dir=tex_dir)
        self.assertFalse(ok)
        self.assertTrue(any("grid object" in e for e in errs))

        # A1-2: Point hs.file at the tp PNG (same size, valid PNG, wrong pixels/aliased!) -> MUST FAIL
        m2 = load_strict_json_file(man_p)
        m2["grid"] = orig_man["grid"]
        m2["scenarios"][0]["maps"]["hs"]["file"] = orig_man["scenarios"][0]["maps"]["tp"]["file"]
        write_man(m2)
        ok, errs, _ = validate_swg_viz(out_json, textures_dir=tex_dir)
        self.assertFalse(ok)
        self.assertTrue(any(("pixel mismatch" in e or "duplicate aliased" in e) for e in errs))

        # A1-2b: Swap physical file bytes between hs.png and tp.png (distinct names, wrong pixels!) -> MUST FAIL
        write_man(orig_man)
        hs_p = os.path.join(tex_dir, orig_man["scenarios"][0]["maps"]["hs"]["file"])
        tp_p = os.path.join(tex_dir, orig_man["scenarios"][0]["maps"]["tp"]["file"])
        with open(hs_p, "rb") as f:
            hs_b = f.read()
        with open(tp_p, "rb") as f:
            tp_b = f.read()
        with open(hs_p, "wb") as f:
            f.write(tp_b)
        with open(tp_p, "wb") as f:
            f.write(hs_b)
        ok, errs, _ = validate_swg_viz(out_json, textures_dir=tex_dir)
        self.assertFalse(ok)
        self.assertTrue(any("pixel mismatch" in e for e in errs))
        with open(hs_p, "wb") as f:
            f.write(hs_b)
        with open(tp_p, "wb") as f:
            f.write(tp_b)

        # A1-3: Remove dir_sincos from manifest -> MUST FAIL
        m3 = load_strict_json_file(man_p)
        m3["scenarios"][0]["maps"] = dict(orig_man["scenarios"][0]["maps"])
        del m3["scenarios"][0]["maps"]["dir_sincos"]
        write_man(m3)
        ok, errs, _ = validate_swg_viz(out_json, textures_dir=tex_dir)
        self.assertFalse(ok)
        self.assertTrue(any("map keys" in e for e in errs))

        # A1-4: Tamper conventions in manifest -> MUST FAIL
        m4 = dict(orig_man)
        m4["conventions"] = dict(orig_man["conventions"])
        m4["conventions"]["dir_convention"] = "CARTESIAN"
        write_man(m4)
        ok, errs, _ = validate_swg_viz(out_json, textures_dir=tex_dir)
        self.assertFalse(ok)
        self.assertTrue(any("conventions object" in e for e in errs))

        # Restore and verify PNG CRC / text chunk / .f32 tamper still rejected
        write_man(orig_man)
        hs_png_path = os.path.join(tex_dir, "s1_hs_u16.png")
        with open(hs_png_path, "rb") as f:
            orig_png = f.read()
        bad_png = bytearray(orig_png)
        bad_png[15] ^= 0xFF
        with open(hs_png_path, "wb") as f:
            f.write(bytes(bad_png))
        ok, errs, _ = validate_swg_viz(out_json, textures_dir=tex_dir)
        self.assertFalse(ok)
        self.assertTrue(any("CRC mismatch" in e for e in errs))
        txt_chunk = struct.pack(">I", 5) + b"tEXt" + b"a\x00bcd" + struct.pack(
            ">I", zlib.crc32(b"tEXta\x00bcd") & 0xFFFFFFFF
        )
        with self.assertRaises(ValueError):
            validate_png_bytes(orig_png[:-12] + txt_chunk + orig_png[-12:], nx, ny, 16, 0)
        with open(hs_png_path, "wb") as f:
            f.write(orig_png)

        f32_path = os.path.join(tex_dir, "s1_spectrum_2d.f32")
        with open(f32_path, "rb") as f:
            orig_f32 = f.read()
        with open(f32_path, "wb") as f:
            f.write(b"\x00" * len(orig_f32))
        ok, errs, _ = validate_swg_viz(out_json, textures_dir=tex_dir)
        self.assertFalse(ok)
        self.assertTrue(any("bytes differ" in e for e in errs))
        with open(f32_path, "wb") as f:
            f.write(orig_f32)
        ok, errs, _ = validate_swg_viz(out_json, textures_dir=tex_dir)
        self.assertTrue(ok, f"Restored A1 should pass: {errs}")

    def test_a2_json_schema_strictness(self) -> None:
        mat1, spc1, nx, ny, _ = self._build_full_synthetic_case("a2")
        base_json = os.path.join(self.tmp, "a2.json")
        export_swg_viz([{"mat": mat1, "spec": spc1, "id": "s1"}], base_json)

        def check_mutated(mut_fn, expect_substr: str) -> None:
            doc = load_strict_json_file(base_json)
            mut_fn(doc)
            mp = os.path.join(self.tmp, "mut.json")
            with open(mp, "w", encoding="utf-8") as f:
                json.dump(doc, f, allow_nan=False)
            ok, errs, _ = validate_swg_viz(mp)
            self.assertFalse(ok, f"Expected FAIL ({expect_substr}) but got PASS")
            self.assertTrue(any(expect_substr in e for e in errs), f"Expected {expect_substr!r} in {errs}")

        # A2-1: Replace complete hs object with wet_mask (uint8, mask units) -> MUST FAIL
        check_mutated(lambda d: d["scenarios"][0]["fields"].__setitem__("hs", dict(d["scenarios"][0]["fields"]["wet_mask"])), "expected dtype 'uint16'")
        # A2-2: Change only tp_from_spec_s to 999 -> MUST FAIL
        check_mutated(lambda d: d["scenarios"][0]["spectrum_2d"].__setitem__("tp_from_spec_s", 999.0), "tp_from_spec_s")
        # A2-3: Change pk_dir_deg away from peak -> MUST FAIL
        check_mutated(lambda d: d["scenarios"][0]["spectrum_2d"].__setitem__("pk_dir_deg", 270.0), "pk_dir_deg")
        # A2-4: Non-binary wet_mask byte (128 -> 0.5) -> MUST FAIL
        check_mutated(
            lambda d: d["scenarios"][0]["fields"]["wet_mask"].__setitem__(
                "b64", base64.b64encode(bytes([128] * (nx * ny))).decode("ascii")
            ),
            "strictly binary",
        )
        # A2-5: dir_deg units contradict conventions.dir_convention -> MUST FAIL
        check_mutated(lambda d: d["scenarios"][0]["fields"]["dir_deg"].__setitem__("units", "deg_cart_toward"), "expected units")
        # Also verify NaN, duplicate keys, bad schema, truncated b64, out-of-range angle, max-bytes
        with open(base_json, "r", encoding="utf-8") as f:
            raw_txt = f.read()
        nan_p = os.path.join(self.tmp, "nan.json")
        with open(nan_p, "w", encoding="utf-8") as f:
            f.write(raw_txt.replace('"wlev_m":0.0', '"wlev_m":NaN', 1))
        ok, _, _ = validate_swg_viz(nan_p)
        self.assertFalse(ok)
        dup_p = os.path.join(self.tmp, "dup.json")
        with open(dup_p, "w", encoding="utf-8") as f:
            f.write('{"schema":"SWG-VIZ/1","schema":"SWG-VIZ/1"}')
        ok, _, _ = validate_swg_viz(dup_p)
        self.assertFalse(ok)
        check_mutated(lambda d: d.__setitem__("schema", "SWG-VIZ/99"), "Invalid schema")
        check_mutated(
            lambda d: d["scenarios"][0]["fields"]["hs"].__setitem__("b64", base64.b64encode(b"\x00\x00").decode("ascii")),
            "byte length",
        )
        check_mutated(
            lambda d: d["scenarios"][0]["fields"]["dir_deg"].__setitem__(
                "b64", base64.b64encode(struct.pack(f"<{nx * ny}H", *([65535] * (nx * ny)))).decode("ascii")
            ),
            "[0, 360)",
        )
        ok, errs, _ = validate_swg_viz(base_json, max_bytes=10)
        self.assertFalse(ok)
        self.assertTrue(any("--max-bytes" in e for e in errs))

    def test_a3_multiframe_spectrum_alignment(self) -> None:
        nx, ny = 3, 3
        xp, yp = _make_xy_grids(nx, ny, 10.0, 10.0)
        bot = [[10.0] * nx for _ in range(ny)]
        mat_p = os.path.join(self.tmp, "a3.mat")
        _write_mat5_file(
            mat_p,
            [
                _pack_mat5_matrix("Xp", xp),
                _pack_mat5_matrix("Yp", yp),
                _pack_mat5_matrix("Botlev", bot),
                _pack_mat5_matrix("Hsig_20250101_000000", [[1.0] * nx for _ in range(ny)]),
                _pack_mat5_matrix("Hsig_20250101_010000", [[2.0] * nx for _ in range(ny)]),
            ],
        )
        # Astra exact counterexample: factors 1 and 4 -> Hs = 24 m vs 48 m (freqs [0.1, 0.2], 4 dirs dtheta=90)
        spc_p = os.path.join(self.tmp, "a3.spc")
        _write_spec2d(
            spc_p,
            freqs=[0.1, 0.2],
            dirs=[0.0, 90.0, 180.0, 270.0],
            locations=[(0.0, 0.0)],
            time_blocks=[
                ("20250101.000000", [("FACTOR", 1.0, [[1] * 4, [1] * 4])]),
                ("20250101.010000", [("FACTOR", 4.0, [[1] * 4, [1] * 4])]),
            ],
        )
        out_f1 = os.path.join(self.tmp, "a3_f1.json")
        p1 = export_swg_viz([{"mat": mat_p, "spec": spc_p, "frame": "1"}], out_f1)
        self.assertEqual(p1["scenarios"][0]["timestamp"], "20250101_010000")
        self.assertEqual(p1["scenarios"][0]["spectrum_2d"]["timestamp"], "20250101.010000")
        self.assertAlmostEqual(p1["scenarios"][0]["spectrum_2d"]["hs_from_spec_m"], 48.0, places=2)

        # Mismatched SPEC2D timestamps -> fail closed
        spc_bad = os.path.join(self.tmp, "a3_mismatch.spc")
        _write_spec2d(
            spc_bad,
            freqs=[0.1, 0.2],
            dirs=[0.0, 90.0, 180.0, 270.0],
            locations=[(0.0, 0.0)],
            time_blocks=[
                ("20250102.000000", [("FACTOR", 1.0, [[1] * 4, [1] * 4])]),
                ("20250102.010000", [("FACTOR", 4.0, [[1] * 4, [1] * 4])]),
            ],
        )
        with self.assertRaises(ValueError):
            export_swg_viz([{"mat": mat_p, "spec": spc_bad, "frame": "1"}], os.path.join(self.tmp, "a3_fail.json"))

        # Timeless MAT-5 + multi-time SPEC2D without --spec-time -> fail closed
        mat_stat = os.path.join(self.tmp, "a3_stat.mat")
        _write_mat5_file(
            mat_stat,
            [
                _pack_mat5_matrix("Xp", xp),
                _pack_mat5_matrix("Yp", yp),
                _pack_mat5_matrix("Botlev", bot),
                _pack_mat5_matrix("Hsig", [[1.0] * nx for _ in range(ny)]),
            ],
        )
        with self.assertRaises(ValueError):
            export_swg_viz([{"mat": mat_stat, "spec": spc_p}], os.path.join(self.tmp, "a3_ambig.json"))

        # Stationary SPEC2D + multi-frame nonstationary MAT-5 without --spec-time -> fail closed
        spc_stat = os.path.join(self.tmp, "a3_stat.spc")
        _write_spec2d(
            spc_stat,
            freqs=[0.1, 0.2],
            dirs=[0.0, 90.0, 180.0, 270.0],
            locations=[(0.0, 0.0)],
            time_blocks=[(None, [("FACTOR", 1.0, [[1] * 4, [1] * 4])])],
        )
        with self.assertRaises(ValueError):
            export_swg_viz([{"mat": mat_p, "spec": spc_stat}], os.path.join(self.tmp, "a3_ambig2.json"))

    def test_a4_spectral_quadrature_sectors_and_freqs(self) -> None:
        # Astra counterexample: open sector 0..240 by 30 (9 bins, closing gap 120 deg)
        sector_dirs = [float(30 * k) for k in range(9)]
        self.assertAlmostEqual(compute_dtheta_deg(sector_dirs), 30.0, places=6)
        spc_sec = os.path.join(self.tmp, "a4_sector.spc")
        _write_spec2d(
            spc_sec,
            freqs=[0.1, 0.2],
            dirs=sector_dirs,
            locations=[(0.0, 0.0)],
            time_blocks=[(None, [("FACTOR", 1.0, [[1] * 9, [1] * 9])])],
        )
        sp = read_spc2d(spc_sec)
        self.assertAlmostEqual(sp["dtheta_deg"], 30.0, places=4)
        self.assertAlmostEqual(sp["hs_from_spec_m"], 4.0 * math.sqrt(27.0), places=3)

        # Single frequency bin (nf=1) -> MUST FAIL
        spc_1f = os.path.join(self.tmp, "a4_1f.spc")
        _write_spec2d(
            spc_1f,
            freqs=[0.1],
            dirs=[0.0, 90.0, 180.0, 270.0],
            locations=[(0.0, 0.0)],
            time_blocks=[(None, [("FACTOR", 1.0, [[10] * 4])])],
        )
        with self.assertRaises(ValueError):
            read_spc2d(spc_1f)

        # Non-uniform direction spacing -> MUST FAIL
        with self.assertRaises(ValueError):
            compute_dtheta_deg([0.0, 30.0, 90.0, 120.0])

        # Validator rejects tampered dtheta_deg (e.g. 40.0 on 30-deg sector)
        mat_p, _, _, _, _ = self._build_full_synthetic_case("a4m")
        out_sec = os.path.join(self.tmp, "a4_sec.json")
        export_swg_viz([{"mat": mat_p, "spec": spc_sec}], out_sec)
        bad_doc = load_strict_json_file(out_sec)
        bad_doc["scenarios"][0]["spectrum_2d"]["dtheta_deg"] = 40.0
        bad_p = os.path.join(self.tmp, "a4_bad_dt.json")
        with open(bad_p, "w", encoding="utf-8") as f:
            json.dump(bad_doc, f, allow_nan=False)
        ok, errs, _ = validate_swg_viz(bad_p)
        self.assertFalse(ok)
        self.assertTrue(any("dtheta_deg" in e for e in errs))

    def test_a5_invalid_spectra_endens_and_angle_wrap(self) -> None:
        # 1. Unknown QUANT -> fail closed
        spc_unk = os.path.join(self.tmp, "a5_unk.spc")
        _write_spec2d(
            spc_unk,
            freqs=[0.1, 0.2],
            dirs=[0.0, 90.0, 180.0, 270.0],
            locations=[(0.0, 0.0)],
            time_blocks=[(None, [("FACTOR", 1.0, [[1, 1, 1, 1], [1, 1, 1, 1]])])],
            quantity="UnknownQuant",
            units="m2/Hz/degr",
        )
        with self.assertRaises(ValueError):
            read_spc2d(spc_unk)

        # 2. NaN / exception (-99) / negative bin inside FACTOR -> fail closed
        spc_nan = os.path.join(self.tmp, "a5_nan.spc")
        _write_spec2d(
            spc_nan,
            freqs=[0.1, 0.2],
            dirs=[0.0, 90.0, 180.0, 270.0],
            locations=[(0.0, 0.0)],
            time_blocks=[(None, [("FACTOR", 1.0, [["NaN", "-99", "1", "1"], ["1", "1", "1", "1"]])])],
        )
        with self.assertRaises(ValueError):
            read_spc2d(spc_nan)

        spc_neg = os.path.join(self.tmp, "a5_neg.spc")
        _write_spec2d(
            spc_neg,
            freqs=[0.1, 0.2],
            dirs=[0.0, 90.0, 180.0, 270.0],
            locations=[(0.0, 0.0)],
            time_blocks=[(None, [("FACTOR", 1.0, [[-5, 1, 1, 1], [1, 1, 1, 1]])])],
        )
        with self.assertRaises(ValueError):
            read_spc2d(spc_neg)

        # 3. Peak angle 359.999 deg -> rounds & wraps to 0.0 (NEVER 360.0) and passes self-validation!
        spc_wrap = os.path.join(self.tmp, "a5_wrap.spc")
        _write_spec2d(
            spc_wrap,
            freqs=[0.1, 0.2],
            dirs=[359.999, 89.999, 179.999, 269.999],
            locations=[(0.0, 0.0)],
            time_blocks=[(None, [("FACTOR", 1.0e-3, [[100, 1, 1, 1], [1, 1, 1, 1]])])],
        )
        mat_p, _, _, _, _ = self._build_full_synthetic_case("a5m")
        out_w = os.path.join(self.tmp, "a5_wrap.json")
        pw = export_swg_viz([{"mat": mat_p, "spec": spc_wrap}], out_w)
        self.assertEqual(pw["scenarios"][0]["spectrum_2d"]["pk_dir_deg"], 0.0)
        ok, errs, _ = validate_swg_viz(out_w)
        self.assertTrue(ok, f"Wrapped 359.999 spec should validate: {errs}")

        # 4. EnDens without rho/grav (no INPUT, no CLI) -> fail closed
        spc_en = os.path.join(self.tmp, "a5_endens.spc")
        _write_spec2d(
            spc_en,
            freqs=[0.1, 0.2],
            dirs=[0.0, 90.0, 180.0, 270.0],
            locations=[(0.0, 0.0)],
            time_blocks=[(None, [("FACTOR", 1.0, [[100] * 4, [100] * 4])])],
            quantity="EnDens",
            units="J/m2/Hz/degr",
        )
        with self.assertRaises(ValueError):
            export_swg_viz([{"mat": mat_p, "spec": spc_en}], os.path.join(self.tmp, "a5_en_fail.json"))

        # 5. EnDens with INPUT (valid SWAN SET order: GRAV -> RHO -> INRHOG -> NAUTICAL) -> exact!
        inp_en = os.path.join(self.tmp, "INPUT_en")
        with open(inp_en, "w", encoding="ascii") as f:
            f.write("SET GRAV 9.80 RHO 1000.0 INRHOG 1 NAUTICAL\n")
        out_en = os.path.join(self.tmp, "a5_en_ok.json")
        pen = export_swg_viz([{"mat": mat_p, "spec": spc_en, "input": inp_en}], out_en)
        # m0 = (4 * 100 * 90) * 0.1 = 3600 J/m^2; m0_var = 3600 / (1000 * 9.80)
        want_hs = 4.0 * math.sqrt(3600.0 / (1000.0 * 9.80))
        self.assertAlmostEqual(pen["scenarios"][0]["spectrum_2d"]["hs_from_spec_m"], want_hs, places=3)
        self.assertEqual(pen["scenarios"][0]["spectrum_2d"]["rho_kg_m3"], 1000.0)
        self.assertEqual(pen["scenarios"][0]["spectrum_2d"]["grav_m_s2"], 9.80)

        inp_en_def = os.path.join(self.tmp, "INPUT_en_def")
        with open(inp_en_def, "w", encoding="ascii") as f:
            f.write("SET INRHOG 1 NAUTICAL\n")
        out_en_def = os.path.join(self.tmp, "a5_en_def.json")
        pen_def = export_swg_viz([{"mat": mat_p, "spec": spc_en, "input": inp_en_def}], out_en_def)
        want_hs_def = 4.0 * math.sqrt(3600.0 / (RHO_SWAN_DEFAULT * GRAV_SWAN_DEFAULT))
        self.assertAlmostEqual(pen_def["scenarios"][0]["spectrum_2d"]["hs_from_spec_m"], want_hs_def, places=3)
        self.assertEqual(pen_def["scenarios"][0]["spectrum_2d"]["rho_kg_m3"], 1025.0)
        self.assertEqual(pen_def["scenarios"][0]["spectrum_2d"]["grav_m_s2"], 9.81)

    def test_a6_regular_cartesian_geometry_guards(self) -> None:
        nx, ny = 3, 3
        bot = [[10.0] * nx for _ in range(ny)]
        hs = [[1.5] * nx for _ in range(ny)]

        # 1. Reversed Yp rows (LAYOUT 1: y=2, 1, 0) -> MUST FAIL
        xp = [[float(i) for i in range(nx)] for _ in range(ny)]
        yp_rev = [[float(ny - 1 - j) for _ in range(nx)] for j in range(ny)]
        p_rev = os.path.join(self.tmp, "a6_rev.mat")
        _write_mat5_file(p_rev, [_pack_mat5_matrix("Xp", xp), _pack_mat5_matrix("Yp", yp_rev), _pack_mat5_matrix("Botlev", bot), _pack_mat5_matrix("Hsig", hs)])
        with self.assertRaises(ValueError):
            export_swg_viz([{"mat": p_rev}], os.path.join(self.tmp, "a6_rev.json"))

        # 2. 90-deg swapped axes (Xp increases with j, Yp with i) -> MUST FAIL
        xp_sw = [[float(j) for _ in range(nx)] for j in range(ny)]
        yp_sw = [[float(i) for i in range(nx)] for _ in range(ny)]
        p_sw = os.path.join(self.tmp, "a6_sw.mat")
        _write_mat5_file(p_sw, [_pack_mat5_matrix("Xp", xp_sw), _pack_mat5_matrix("Yp", yp_sw), _pack_mat5_matrix("Botlev", bot), _pack_mat5_matrix("Hsig", hs)])
        with self.assertRaises(ValueError):
            export_swg_viz([{"mat": p_sw}], os.path.join(self.tmp, "a6_sw.json"))

        # 3. Non-uniform / stretched spacing -> MUST FAIL
        xp_str = [[0.0, 10.0, 35.0] for _ in range(ny)]
        yp_ok = [[float(j * 10.0) for _ in range(nx)] for j in range(ny)]
        p_str = os.path.join(self.tmp, "a6_str.mat")
        _write_mat5_file(p_str, [_pack_mat5_matrix("Xp", xp_str), _pack_mat5_matrix("Yp", yp_ok), _pack_mat5_matrix("Botlev", bot), _pack_mat5_matrix("Hsig", hs)])
        with self.assertRaises(ValueError):
            export_swg_viz([{"mat": p_str}], os.path.join(self.tmp, "a6_str.json"))

        # 4. Rotated INPUT CGRID (alpc != 0) -> MUST FAIL specifically on rotation
        p_noxy = os.path.join(self.tmp, "a6_noxy.mat")
        _write_mat5_file(p_noxy, [_pack_mat5_matrix("Botlev", bot), _pack_mat5_matrix("Hsig", hs)])
        inp_rot = os.path.join(self.tmp, "INPUT_rot")
        with open(inp_rot, "w", encoding="ascii") as f:
            f.write(
                "CGRID REG 0.0 0.0 15.0 20.0 20.0 2 2 CIRCLE 36 0.05 1.0 24\n"
                "BLOCK 'COMPGRID' NOHEAD 'a6_noxy.mat' LAYOUT 3 BOTLEV HSIGN\n"
            )
        with self.assertRaisesRegex(ValueError, "Rotated INPUT CGRID"):
            export_swg_viz([{"mat": p_noxy, "input": inp_rot}], os.path.join(self.tmp, "a6_rot.json"))

        # 5. COORD SPHERICAL -> MUST FAIL specifically on spherical coordinates
        inp_sph = os.path.join(self.tmp, "INPUT_sph")
        with open(inp_sph, "w", encoding="ascii") as f:
            f.write(
                "COORD SPHERICAL\n"
                "CGRID REG -16.0 28.0 0.0 0.2 0.2 2 2 CIRCLE 36 0.05 1.0 24\n"
                "BLOCK 'COMPGRID' NOHEAD 'a6_noxy.mat' LAYOUT 3 BOTLEV HSIGN\n"
            )
        with self.assertRaisesRegex(ValueError, "COORD SPHERICAL"):
            export_swg_viz([{"mat": p_noxy, "input": inp_sph}], os.path.join(self.tmp, "a6_sph.json"))

    def test_a7_cross_scenario_compatibility(self) -> None:
        nx, ny = 3, 3
        xp0, yp0 = _make_xy_grids(nx, ny, 10.0, 10.0, x0=0.0)
        xp10, _ = _make_xy_grids(nx, ny, 10.0, 10.0, x0=10.0)
        bot0 = [[10.0] * nx for _ in range(ny)]
        bot_diff = [[20.0] * nx for _ in range(ny)]
        hs = [[1.5] * nx for _ in range(ny)]
        wdir = [[0.0] * nx for _ in range(ny)]

        m0 = os.path.join(self.tmp, "a7_0.mat")
        _write_mat5_file(m0, [_pack_mat5_matrix("Xp", xp0), _pack_mat5_matrix("Yp", yp0), _pack_mat5_matrix("Botlev", bot0), _pack_mat5_matrix("Hsig", hs), _pack_mat5_matrix("Dir", wdir)])

        # 1. Shifted x0=10 -> MUST FAIL
        m_x10 = os.path.join(self.tmp, "a7_x10.mat")
        _write_mat5_file(m_x10, [_pack_mat5_matrix("Xp", xp10), _pack_mat5_matrix("Yp", yp0), _pack_mat5_matrix("Botlev", bot0), _pack_mat5_matrix("Hsig", hs), _pack_mat5_matrix("Dir", wdir)])
        with self.assertRaises(ValueError):
            export_swg_viz([{"mat": m0, "id": "c0"}, {"mat": m_x10, "id": "c1"}], os.path.join(self.tmp, "a7_f1.json"))

        # 2. Different Botlev -> MUST FAIL
        m_bdiff = os.path.join(self.tmp, "a7_bdiff.mat")
        _write_mat5_file(m_bdiff, [_pack_mat5_matrix("Xp", xp0), _pack_mat5_matrix("Yp", yp0), _pack_mat5_matrix("Botlev", bot_diff), _pack_mat5_matrix("Hsig", hs), _pack_mat5_matrix("Dir", wdir)])
        with self.assertRaises(ValueError):
            export_swg_viz([{"mat": m0, "id": "c0"}, {"mat": m_bdiff, "id": "c1"}], os.path.join(self.tmp, "a7_f2.json"))

        # 3. Conflicting SET NAUTICAL vs SET CARTESIAN -> MUST FAIL
        inp_n = os.path.join(self.tmp, "INP_naut")
        inp_c = os.path.join(self.tmp, "INP_cart")
        with open(inp_n, "w", encoding="ascii") as f:
            f.write("SET NAUTICAL\n")
        with open(inp_c, "w", encoding="ascii") as f:
            f.write("SET CARTESIAN\n")
        with self.assertRaises(ValueError):
            export_swg_viz(
                [{"mat": m0, "input": inp_n, "id": "c0"}, {"mat": m0, "input": inp_c, "id": "c1"}],
                os.path.join(self.tmp, "a7_f3.json"),
            )

    def test_a8_depmin_wet_only_slope_and_missing_bathymetry(self) -> None:
        nx, ny = 3, 3
        xp, yp = _make_xy_grids(nx, ny, 1.0, 1.0)
        # Astra counterexample: col 0 is 1.0 m wet, col 1 is 0.4 m shallow, col 2 is -9.0 m dry land!
        bot = [[1.0, 0.4, -9.0] for _ in range(ny)]
        dep = [[1.0, 0.4, float("nan")] for _ in range(ny)]
        hs = [[1.0, 0.5, float("nan")] for _ in range(ny)]
        tp = [[10.0, 10.0, float("nan")] for _ in range(ny)]
        mat_p = os.path.join(self.tmp, "a8.mat")
        _write_mat5_file(
            mat_p,
            [
                _pack_mat5_matrix("Xp", xp),
                _pack_mat5_matrix("Yp", yp),
                _pack_mat5_matrix("Botlev", bot),
                _pack_mat5_matrix("Depth", dep),
                _pack_mat5_matrix("Hsig", hs),
                _pack_mat5_matrix("RTpeak", tp),
            ],
        )

        # With depmin=0.8: col 1 (0.4 m < 0.8 m) AND col 2 (-9.0 m dry) MUST be excluded!
        # Only col 0 (constant 1.0 m) is wet -> slope = 0.0, xi = 0.0 (NEVER 10.0!)
        out_p = os.path.join(self.tmp, "a8.json")
        p = export_swg_viz([{"mat": mat_p, "depmin": 0.8}], out_p)
        wet = decode_quant(p["scenarios"][0]["fields"]["wet_mask"], nx * ny)
        slope = decode_quant(p["static"]["bed_slope"], nx * ny)
        xi = decode_quant(p["scenarios"][0]["fields"]["iribarren"], nx * ny)
        self.assertEqual(sum(1 for v in wet if v > 0.5), 3)  # only col 0 (3 cells)
        self.assertEqual(max(slope), 0.0)
        self.assertEqual(max(xi), 0.0)

        # Varying tides: intertidal shelf col 1 (bot=0.2 m) is dry at low tide (wlev=-0.5) and wet at high tide (wlev=+0.5)
        bot_t = [[2.0, 0.2, -5.0] for _ in range(ny)]
        mat_low = os.path.join(self.tmp, "a8_low.mat")
        _write_mat5_file(
            mat_low,
            [
                _pack_mat5_matrix("Xp", xp),
                _pack_mat5_matrix("Yp", yp),
                _pack_mat5_matrix("Botlev", bot_t),
                _pack_mat5_matrix("Depth", [[1.5, float("nan"), float("nan")] for _ in range(ny)]),
                _pack_mat5_matrix("Hsig", [[1.0, float("nan"), float("nan")] for _ in range(ny)]),
                _pack_mat5_matrix("RTpeak", [[10.0, float("nan"), float("nan")] for _ in range(ny)]),
            ],
        )
        mat_high = os.path.join(self.tmp, "a8_high.mat")
        _write_mat5_file(
            mat_high,
            [
                _pack_mat5_matrix("Xp", xp),
                _pack_mat5_matrix("Yp", yp),
                _pack_mat5_matrix("Botlev", bot_t),
                _pack_mat5_matrix("Depth", [[2.5, 0.7, float("nan")] for _ in range(ny)]),
                _pack_mat5_matrix("Hsig", [[1.0, 0.5, float("nan")] for _ in range(ny)]),
                _pack_mat5_matrix("RTpeak", [[10.0, 10.0, float("nan")] for _ in range(ny)]),
            ],
        )
        out_tides = os.path.join(self.tmp, "a8_tides.json")
        pt = export_swg_viz(
            [{"mat": mat_low, "id": "low", "wlev": -0.5}, {"mat": mat_high, "id": "high", "wlev": 0.5}],
            out_tides,
        )
        xi_low = decode_quant(pt["scenarios"][0]["fields"]["iribarren"], nx * ny)
        xi_high = decode_quant(pt["scenarios"][1]["fields"]["iribarren"], nx * ny)
        # Low tide: col 0 is isolated wet (col 1 dry) -> low-tide xi is 0.0; high tide: col 0 sees col 1 -> xi > 0!
        self.assertEqual(max(xi_low), 0.0)
        self.assertGreater(max(xi_high), 0.5)

        # Missing bathymetry (no Botlev, no Depth, no --bottom) -> MUST FAIL CLOSED
        mat_nobot = os.path.join(self.tmp, "a8_nobot.mat")
        _write_mat5_file(
            mat_nobot,
            [_pack_mat5_matrix("Xp", xp), _pack_mat5_matrix("Yp", yp), _pack_mat5_matrix("Hsig", [[1.0] * nx for _ in range(ny)])],
        )
        with self.assertRaises(ValueError):
            export_swg_viz([{"mat": mat_nobot}], os.path.join(self.tmp, "a8_nobot.json"))

    def test_a9_breaking_observable_and_units(self) -> None:
        nx, ny = 3, 3
        xp, yp = _make_xy_grids(nx, ny, 10.0, 10.0)
        bot = [[5.0 + i for i in range(nx)] for _ in range(ny)]
        hs = [[1.2] * nx for _ in range(ny)]
        tp = [[10.0] * nx for _ in range(ny)]
        dissip = [[3.0] * nx for _ in range(ny)]

        # Dissip alone MUST NOT alias to dissurf, and breaking_cells MUST be omitted!
        mat_dis = os.path.join(self.tmp, "a9_dissip.mat")
        _write_mat5_file(
            mat_dis,
            [
                _pack_mat5_matrix("Xp", xp),
                _pack_mat5_matrix("Yp", yp),
                _pack_mat5_matrix("Botlev", bot),
                _pack_mat5_matrix("Hsig", hs),
                _pack_mat5_matrix("RTpeak", tp),
                _pack_mat5_matrix("Dissip", dissip),
            ],
        )
        out_dis = os.path.join(self.tmp, "a9_dis.json")
        p_dis = export_swg_viz([{"mat": mat_dis}], out_dis)
        self.assertNotIn("dissurf", p_dis["scenarios"][0]["fields"])
        self.assertNotIn("breaking_cells", p_dis["scenarios"][0]["summary"])
        self.assertNotIn("iribarren_breaking_median", p_dis["scenarios"][0]["summary"])

        # Ssurf with INRHOG=1 (W/m^2) uses rho*grav*1e-4 (~1.0055 W/m^2) threshold
        mat_ss = os.path.join(self.tmp, "a9_ssurf.mat")
        _write_mat5_file(
            mat_ss,
            [
                _pack_mat5_matrix("Xp", xp),
                _pack_mat5_matrix("Yp", yp),
                _pack_mat5_matrix("Botlev", bot),
                _pack_mat5_matrix("Hsig", hs),
                _pack_mat5_matrix("RTpeak", tp),
                _pack_mat5_matrix("Ssurf", [[0.5 if i == 0 else 5.0 for i in range(nx)] for _ in range(ny)]),
            ],
        )
        inp_e = os.path.join(self.tmp, "INP_inrhog1")
        with open(inp_e, "w", encoding="ascii") as f:
            f.write("SET INRHOG 1\n")
        out_ss = os.path.join(self.tmp, "a9_ss.json")
        p_ss = export_swg_viz([{"mat": mat_ss, "input": inp_e}], out_ss)
        self.assertEqual(p_ss["scenarios"][0]["fields"]["dissurf"]["units"], "W/m^2")
        # 0.5 W/m^2 < ~1.0055 W/m^2 (not breaking); 5.0 W/m^2 > threshold (6 cells breaking)
        self.assertEqual(p_ss["scenarios"][0]["summary"]["breaking_cells"], 6)

    def test_a10_texel_center_uv_and_sanitized_ids(self) -> None:
        mat1, _, _, _, _ = self._build_full_synthetic_case("a10")
        out_json = os.path.join(self.tmp, "a10.json")
        tex_dir = os.path.join(self.tmp, "a10_tex")
        export_swg_viz(
            [
                {"mat": mat1, "id": "run/alpha beta"},
                {"mat": mat1, "id": "run_alpha_beta"},
            ],
            out_json,
            textures_dir=tex_dir,
        )
        man = load_strict_json_file(os.path.join(tex_dir, "textures_manifest.json"))
        self.assertEqual(man["uv_mapping"], TEXEL_CENTER_UV_MAPPING)
        self.assertEqual(man["scenarios"][0]["file_prefix"], "run_alpha_beta")
        self.assertEqual(man["scenarios"][1]["file_prefix"], "run_alpha_beta_2")
        ok, errs, _ = validate_swg_viz(out_json, textures_dir=tex_dir)
        self.assertTrue(ok, f"Sanitized/suffixed texture pack should pass: {errs}")
        self.assertEqual(load_strict_json_file(out_json)["schema"], SCHEMA_VERSION)

    # ------------------------------------------------------------------ Pass-2 Critic P2-1..P2-4 Regressions

    def test_p2_1_continued_swan_input_set_and_comments(self) -> None:
        nx, ny = 3, 3
        xp, yp = _make_xy_grids(nx, ny, 10.0, 10.0)
        bot = [[5.0 + i for i in range(nx)] for _ in range(ny)]
        hs = [[1.5] * nx for _ in range(ny)]
        tp = [[10.0] * nx for _ in range(ny)]
        # With rho=1000, grav=9.5, inrhog=1 -> breaking threshold is 1e-4 * 1000 * 9.5 = 0.95 W/m^2
        # Col 0 = 0.50 W/m^2 (below 0.95), col 1 = 0.98 W/m^2 (above 0.95, below default 1.0055!), col 2 = 2.0 W/m^2
        ssurf = [[0.50 if i == 0 else (0.98 if i == 1 else 2.0) for i in range(nx)] for _ in range(ny)]
        mat_p = os.path.join(self.tmp, "p2_1.mat")
        _write_mat5_file(
            mat_p,
            [
                _pack_mat5_matrix("Xp", xp),
                _pack_mat5_matrix("Yp", yp),
                _pack_mat5_matrix("Botlev", bot),
                _pack_mat5_matrix("Hsig", hs),
                _pack_mat5_matrix("RTpeak", tp),
                _pack_mat5_matrix("Ssurf", ssurf),
            ],
        )
        spc_en = os.path.join(self.tmp, "p2_1_endens.spc")
        _write_spec2d(
            spc_en,
            freqs=[0.1, 0.2],
            dirs=[0.0, 90.0, 180.0, 270.0],
            locations=[(0.0, 0.0)],
            time_blocks=[(None, [("FACTOR", 1.0, [[100] * 4, [100] * 4])])],
            quantity="EnDens",
            units="J/m2/Hz/degr",
        )
        # Astra Pass-2 counterexample: continued SET with & + inline $ ... $ + ! comments + _ continuation
        inp_p = os.path.join(self.tmp, "INPUT_p2_1")
        with open(inp_p, "w", encoding="ascii") as f:
            f.write(
                "$ Header comment\n"
                "SET LEVEL 0.10 CARTESIAN ! initial set overridden below\n"
                "SET LEVEL 0.30 $ inline tide $ DEPMIN 0.07 & ! continuation via &\n"
                "    GRAV 9.5 RHO 1000 _\n"
                "    INRHOG=1 NAUTICAL $ end inline $\n"
                "BLOCK 'COMPGRID' NOHEAD 'quoted_file&1$x.mat' LAY-OUT 3 HSIGN\n"
            )
        meta = parse_swan_input(inp_p)
        self.assertAlmostEqual(meta["wlev_m"], 0.30, places=6)
        self.assertAlmostEqual(meta["grav_m_s2"], 9.5, places=6)
        self.assertAlmostEqual(meta["rho_kg_m3"], 1000.0, places=6)
        self.assertEqual(meta["inrhog"], 1)
        self.assertEqual(meta["dir_convention"], "NAUTICAL")
        self.assertAlmostEqual(meta["depmin_m"], 0.07, places=6)
        self.assertEqual(len(meta["blocks"]), 1)
        self.assertEqual(meta["blocks"][0]["file"], "quoted_file&1$x.mat")
        self.assertEqual(meta["blocks"][0]["layout"], 3)

        out_p = os.path.join(self.tmp, "p2_1.json")
        payload = export_swg_viz([{"mat": mat_p, "spec": spc_en, "input": inp_p}], out_p)
        sc = payload["scenarios"][0]
        self.assertAlmostEqual(sc["wlev_m"], 0.30, places=6)
        self.assertEqual(sc["fields"]["dissurf"]["units"], "W/m^2")
        # 0.98 W/m^2 > 0.95 W/m^2 (rho=1000, grav=9.5), whereas default 1025*9.81*1e-4=1.0055 would misclassify it!
        self.assertEqual(sc["summary"]["breaking_cells"], 6)
        want_hs = 4.0 * math.sqrt(3600.0 / (1000.0 * 9.5))
        self.assertAlmostEqual(sc["spectrum_2d"]["hs_from_spec_m"], want_hs, places=3)
        self.assertEqual(sc["spectrum_2d"]["rho_kg_m3"], 1000.0)
        self.assertEqual(sc["spectrum_2d"]["grav_m_s2"], 9.5)

        # Positional SET with empty comma slots (LEVEL=0.25, skip NOR, DEPMIN=0.12)
        inp_pos = os.path.join(self.tmp, "INPUT_pos")
        with open(inp_pos, "w", encoding="ascii") as f:
            f.write("SET 0.25, , 0.12\n")
        m_pos = parse_swan_input(inp_pos)
        self.assertAlmostEqual(m_pos["wlev_m"], 0.25, places=6)
        self.assertAlmostEqual(m_pos["depmin_m"], 0.12, places=6)

    def test_p2_2_block_layout_verification_without_xp_yp(self) -> None:
        nx, ny = 3, 3
        bot = [[10.0] * nx for _ in range(ny)]
        hs = [[1.5] * nx for _ in range(ny)]

        def make_noxy_mat(fname: str) -> str:
            p = os.path.join(self.tmp, fname)
            _write_mat5_file(p, [_pack_mat5_matrix("Botlev", bot), _pack_mat5_matrix("Hsig", hs)])
            return p

        m_l3 = make_noxy_mat("f_l3.mat")
        m_l1 = make_noxy_mat("f_l1.mat")
        m_def = make_noxy_mat("f_def.mat")
        m_cont = make_noxy_mat("f_lay3_cont.mat")
        m_sub = make_noxy_mat("f_sub.mat")
        m_unlisted = make_noxy_mat("f_unlisted.mat")

        inp_p = os.path.join(self.tmp, "INPUT_blocks")
        with open(inp_p, "w", encoding="ascii") as f:
            f.write(
                "CGRID REG 0.0 0.0 0.0 20.0 20.0 2 2 CIRCLE 36 0.05 1.0 24\n"
                "BLOCK 'COMPGRID' NOHEAD 'f_l3.mat' LAYOUT 3 BOTLEV HSIGN\n"
                "BLOCK 'COMPGRID' NOHEAD 'f_l1.mat' LAYOUT 1 BOTLEV HSIGN\n"
                "BLOCK 'COMPGRID' NOHEAD 'f_def.mat' BOTLEV HSIGN\n"
                "BLOCK 'COMPGRID' NOHEAD 'f_lay3_cont.mat' &\n"
                "      LAY-OUT 3 BOTLEV HSIGN\n"
                "BLOCK 'SUBFRAME' NOHEAD 'f_sub.mat' LAY 3 BOTLEV HSIGN\n"
            )

        # LAYOUT 1 without Xp/Yp -> MUST FAIL CLOSED
        with self.assertRaises(ValueError):
            export_swg_viz([{"mat": m_l1, "input": inp_p}], os.path.join(self.tmp, "p2_2_fail1.json"))

        # Omitted LAYOUT (SWAN default is 1) without Xp/Yp -> MUST FAIL CLOSED
        with self.assertRaises(ValueError):
            export_swg_viz([{"mat": m_def, "input": inp_p}], os.path.join(self.tmp, "p2_2_fail_def.json"))

        # Unlisted .mat file when INPUT declares .mat BLOCKs and Xp/Yp are absent -> MUST FAIL CLOSED
        with self.assertRaises(ValueError):
            export_swg_viz([{"mat": m_unlisted, "input": inp_p}], os.path.join(self.tmp, "p2_2_fail_un.json"))

        # Subframe BLOCK (not 'COMPGRID') without Xp/Yp -> MUST FAIL CLOSED
        with self.assertRaises(ValueError):
            export_swg_viz([{"mat": m_sub, "input": inp_p}], os.path.join(self.tmp, "p2_2_fail_sub.json"))

        # Second scenario in multi-scenario bundle pointing at LAYOUT 1 -> MUST FAIL CLOSED
        with self.assertRaises(ValueError):
            export_swg_viz(
                [{"mat": m_l3, "input": inp_p, "id": "ok"}, {"mat": m_l1, "input": inp_p, "id": "bad"}],
                os.path.join(self.tmp, "p2_2_fail_sc2.json"),
            )

        # Positive counterparts: LAYOUT 3 and continued LAY-OUT 3 PASS
        p_ok = export_swg_viz([{"mat": m_l3, "input": inp_p}], os.path.join(self.tmp, "p2_2_ok.json"))
        self.assertEqual(p_ok["metadata"]["geometry_source"], "input_cgrid")
        p_ok2 = export_swg_viz([{"mat": m_cont, "input": inp_p}], os.path.join(self.tmp, "p2_2_ok2.json"))
        self.assertEqual(p_ok2["metadata"]["geometry_source"], "input_cgrid")

    def test_p2_3_bounded_origin_and_extent_tolerance(self) -> None:
        nx, ny = 3, 3
        dx, dy = 10.0, 10.0
        bot = [[10.0] * nx for _ in range(ny)]
        hs = [[1.5] * nx for _ in range(ny)]

        def make_utm_mat(fname: str, x0: float, y0: float = 0.0, elem_type: int = 9, mx_class: int = 6) -> str:
            xp, yp = _make_xy_grids(nx, ny, dx, dy, x0=x0, y0=y0)
            p = os.path.join(self.tmp, fname)
            _write_mat5_file(
                p,
                [
                    _pack_mat5_matrix("Xp", xp, elem_type=elem_type, mx_class=mx_class),
                    _pack_mat5_matrix("Yp", yp, elem_type=elem_type, mx_class=mx_class),
                    _pack_mat5_matrix("Botlev", bot),
                    _pack_mat5_matrix("Hsig", hs),
                ],
            )
            return p

        m_500k = make_utm_mat("utm_500000.mat", 500000.0)
        m_500k_10 = make_utm_mat("utm_500010.mat", 500010.0)
        m_500k_1 = make_utm_mat("utm_500001.mat", 500001.0)
        m_500k_ulp = make_utm_mat("utm_500000_ulp.mat", 500000.03125, elem_type=7, mx_class=7)
        m_5m_0 = make_utm_mat("utm_y5m.mat", 500000.0, 5000000.0)
        m_5m_10 = make_utm_mat("utm_y5m10.mat", 500000.0, 5000010.0)

        # Astra exact counterexample: x0=500000 vs x0=500010 at dx=10 m -> MUST FAIL CLOSED
        with self.assertRaises(ValueError):
            export_swg_viz(
                [{"mat": m_500k, "id": "a"}, {"mat": m_500k_10, "id": "b"}],
                os.path.join(self.tmp, "p2_3_fail10.json"),
            )

        # Even 1 m shift at x0=500000 (> 0.477 m ULP/cell bound) -> MUST FAIL CLOSED
        with self.assertRaises(ValueError):
            export_swg_viz(
                [{"mat": m_500k, "id": "a"}, {"mat": m_500k_1, "id": "b"}],
                os.path.join(self.tmp, "p2_3_fail1.json"),
            )

        # Large UTM northing y0=5,000,000 vs 5,000,010 -> MUST FAIL CLOSED (strictly capped at 0.05*dy=0.5 m)
        with self.assertRaises(ValueError):
            export_swg_viz(
                [{"mat": m_5m_0, "id": "a"}, {"mat": m_5m_10, "id": "b"}],
                os.path.join(self.tmp, "p2_3_fail_y.json"),
            )

        # MAT vs CLI --x0 conflict at x0=500000 vs 500010 -> MUST FAIL CLOSED
        with self.assertRaises(ValueError):
            export_swg_viz([{"mat": m_500k}], os.path.join(self.tmp, "p2_3_fail_cli.json"), x0=500010.0)

        # MAT vs INPUT CGRID conflict at x0=500000 vs 500010 -> MUST FAIL CLOSED
        inp_shift = os.path.join(self.tmp, "INPUT_utm_shift")
        with open(inp_shift, "w", encoding="ascii") as f:
            f.write("CGRID REG 500010.0 0.0 0.0 20.0 20.0 2 2 CIRCLE 36 0.05 1.0 24\n")
        with self.assertRaises(ValueError):
            export_swg_viz([{"mat": m_500k, "input": inp_shift}], os.path.join(self.tmp, "p2_3_fail_inp.json"))

        # Positive counterpart: 1 float32 ULP (0.03125 m at 500 km) -> PASSES
        p_ok = export_swg_viz(
            [{"mat": m_500k, "id": "a"}, {"mat": m_500k_ulp, "id": "b"}],
            os.path.join(self.tmp, "p2_3_ok.json"),
        )
        self.assertEqual(len(p_ok["scenarios"]), 2)

    def test_p2_4_explicit_bottom_validated_against_scenarios(self) -> None:
        nx, ny = 3, 3
        xp, yp = _make_xy_grids(nx, ny, 10.0, 10.0)
        hs = [[1.5] * nx for _ in range(ny)]

        bot10_p = os.path.join(self.tmp, "bot10.bot")
        with open(bot10_p, "w", encoding="ascii") as f:
            for _ in range(ny):
                f.write("10.0 10.0 10.0\n")

        def make_mat(fname: str, bot_v: float | None, dep_v: float | None) -> str:
            elems = [_pack_mat5_matrix("Xp", xp), _pack_mat5_matrix("Yp", yp), _pack_mat5_matrix("Hsig", hs)]
            if bot_v is not None:
                elems.append(_pack_mat5_matrix("Botlev", [[bot_v] * nx for _ in range(ny)]))
            if dep_v is not None:
                elems.append(_pack_mat5_matrix("Depth", [[dep_v] * nx for _ in range(ny)]))
            p = os.path.join(self.tmp, fname)
            _write_mat5_file(p, elems)
            return p

        m_a = make_mat("p2_4_a.mat", 10.0, 10.0)
        m_b = make_mat("p2_4_b.mat", 20.0, 20.0)
        m_b_dep = make_mat("p2_4_b_dep.mat", None, 20.0)
        m_b_bot = make_mat("p2_4_b_bot.mat", 20.0, None)
        m_b_tide = make_mat("p2_4_b_tide.mat", 10.0, 10.5)

        # Astra exact counterexample: A=10m, B=20m, uniform 10m --bottom -> MUST FAIL CLOSED
        with self.assertRaises(ValueError):
            export_swg_viz(
                [{"mat": m_a, "id": "a", "wlev": 0.0}, {"mat": m_b, "id": "b", "wlev": 0.0}],
                os.path.join(self.tmp, "p2_4_fail1.json"),
                bottom_path=bot10_p,
                idla=4,
            )

        # Depth-only Scenario B (20 m) vs 10 m --bottom -> MUST FAIL CLOSED
        with self.assertRaises(ValueError):
            export_swg_viz(
                [{"mat": m_a, "id": "a", "wlev": 0.0}, {"mat": m_b_dep, "id": "b", "wlev": 0.0}],
                os.path.join(self.tmp, "p2_4_fail2.json"),
                bottom_path=bot10_p,
                idla=4,
            )

        # Botlev-only Scenario B (20 m) vs 10 m --bottom -> MUST FAIL CLOSED
        with self.assertRaises(ValueError):
            export_swg_viz(
                [{"mat": m_a, "id": "a", "wlev": 0.0}, {"mat": m_b_bot, "id": "b", "wlev": 0.0}],
                os.path.join(self.tmp, "p2_4_fail3.json"),
                bottom_path=bot10_p,
                idla=4,
            )

        # Scenario wet where supplied --bottom is excluded (-999) -> MUST FAIL CLOSED
        bot_exc_p = os.path.join(self.tmp, "bot_exc.bot")
        with open(bot_exc_p, "w", encoding="ascii") as f:
            f.write("10.0 10.0 10.0\n10.0 -999.0 10.0\n10.0 10.0 10.0\n")
        with self.assertRaises(ValueError):
            export_swg_viz(
                [{"mat": m_a, "id": "a", "wlev": 0.0}],
                os.path.join(self.tmp, "p2_4_fail4.json"),
                bottom_path=bot_exc_p,
                idla=4,
                exc_val=-999.0,
            )

        # Positive counterpart: A (wlev=0, Depth=10) + B (wlev=+0.5, Depth=10.5) both match 10 m --bottom -> PASSES
        out_ok = os.path.join(self.tmp, "p2_4_ok.json")
        p_ok = export_swg_viz(
            [{"mat": m_a, "id": "a", "wlev": 0.0}, {"mat": m_b_tide, "id": "b", "wlev": 0.5}],
            out_ok,
            bottom_path=bot10_p,
            idla=4,
        )
        self.assertEqual(p_ok["metadata"]["bathymetry_source"], "bottom_file")
        self.assertEqual(len(p_ok["scenarios"]), 2)

    # ------------------------------------------------------------------ Pass-3 / Consortium Pre-Registered Gate

    def test_p3_consortium_set_and_lexer_rules(self) -> None:
        nx, ny = 3, 3
        xp, yp = _make_xy_grids(nx, ny, 10.0, 10.0)
        bot = [[10.0] * nx for _ in range(ny)]
        hs = [[1.5] * nx for _ in range(ny)]
        wat = [[0.30] * nx for _ in range(ny)]
        mat_p = os.path.join(self.tmp, "p3_set.mat")
        _write_mat5_file(
            mat_p,
            [
                _pack_mat5_matrix("Xp", xp),
                _pack_mat5_matrix("Yp", yp),
                _pack_mat5_matrix("Botlev", bot),
                _pack_mat5_matrix("Hsig", hs),
                _pack_mat5_matrix("Watlev", wat),
            ],
        )

        # Pass-3 Blocker #1 repro: SET LEVEL 0.30 then SET NAUTICAL 4.0 -> PWTAIL=4.0, wlev_m MUST stay 0.30!
        inp_pwt = os.path.join(self.tmp, "INPUT_pwtail")
        with open(inp_pwt, "w", encoding="ascii") as f:
            f.write("SET LEVEL 0.30\nSET NAUTICAL 4.0\n")
        meta = parse_swan_input(inp_pwt)
        self.assertAlmostEqual(meta["wlev_m"], 0.30, places=6)
        self.assertEqual(meta["dir_convention"], "NAUTICAL")
        p_ok = export_swg_viz([{"mat": mat_p, "input": inp_pwt}], os.path.join(self.tmp, "p3_pwt.json"))
        self.assertAlmostEqual(p_ok["scenarios"][0]["wlev_m"], 0.30, places=6)

        # Defence in depth: MAT Watlev (0.30) conflicting with resolved wlev (4.0) MUST fail closed
        with self.assertRaisesRegex(ValueError, "Watlev.*conflicts"):
            export_swg_viz([{"mat": mat_p, "wlev": 4.0}], os.path.join(self.tmp, "p3_wlev_mismatch.json"))

        # Spatially varying MAT Watlev MUST fail closed (never averaged!)
        wat_var = [[0.10 * (i + j) for i in range(nx)] for j in range(ny)]
        mat_wvar = os.path.join(self.tmp, "p3_wvar.mat")
        _write_mat5_file(
            mat_wvar,
            [
                _pack_mat5_matrix("Xp", xp),
                _pack_mat5_matrix("Yp", yp),
                _pack_mat5_matrix("Botlev", bot),
                _pack_mat5_matrix("Hsig", hs),
                _pack_mat5_matrix("Watlev", wat_var),
            ],
        )
        with self.assertRaisesRegex(ValueError, "spatially varying"):
            export_swg_viz([{"mat": mat_wvar}], os.path.join(self.tmp, "p3_wvar.json"))

        # Consortium SET & lexer refusals (every item asserts a specific diagnostic substring!)
        refusals: list[tuple[str, str, str]] = [
            ("set_curv_real", "SET CURV 0.3\n", r"PRINTF.*LEESEL INT"),
            ("set_leve_abbrev", "SET LEVE 0.3\n", r"unexpected or out-of-order.*'LEVE'"),
            ("set_out_of_order", "SET GRAV 9.5 LEVEL 0.3\n", r"unexpected or out-of-order.*'LEVEL'"),
            ("set_naut_cart", "SET NAUT CART\n", r"unexpected or out-of-order.*'CART'"),
            ("set_inrhog_real", "SET INRHOG 1.\n", r"INRHOG.*LEESEL INT"),
            ("set_nrep", "SET 3*0.5\n", r"repetition syntax"),
            ("set_slash", "SET LEVEL 0.3 /\n", r"end-of-record '/'"),
            ("set_lparen", "SET (LEVEL 0.3)\n", r"grouping '\('"),
            ("set_othr_3x", "SET LEVEL 3x\n", r"unrecognized/malformed token '3x'"),
            ("set_othr_100", "SET 1.0.0\n", r"unrecognized/malformed token '1\.0\.0'"),
            ("set_othr_dash", "SET -\n", r"unrecognized/malformed token '-'"),
            ("set_ambig_settings", "SETTINGS LEVEL 0.3\n", r"ambiguous command head 'SETTINGS'"),
            ("set_ambig_setx", "SETX 0.3\n", r"ambiguous command head 'SETX'"),
        ]
        for tag, content, pattern in refusals:
            p_in = os.path.join(self.tmp, f"INPUT_{tag}")
            with open(p_in, "w", encoding="ascii") as f:
                f.write(content)
            with self.assertRaisesRegex(ValueError, pattern, msg=f"Failed refusal check {tag}"):
                parse_swan_input(p_in)

        # Positive check: SET CURV 0 sets PRINTF=0 (valid INT), leaving wlev_m untouched
        inp_curv0 = os.path.join(self.tmp, "INPUT_curv0")
        with open(inp_curv0, "w", encoding="ascii") as f:
            f.write("SET LEVEL 0.30\nSET CURV 0\n")
        self.assertAlmostEqual(parse_swan_input(inp_curv0)["wlev_m"], 0.30, places=6)

    def test_p3_consortium_block_realpath_and_no_fallback(self) -> None:
        nx, ny = 3, 3
        bot = [[10.0] * nx for _ in range(ny)]
        hs = [[1.5] * nx for _ in range(ny)]

        three_p = os.path.join(self.tmp, "three.mat")
        one_p = os.path.join(self.tmp, "one.mat")
        alt_dir = os.path.join(self.tmp, "alt")
        os.makedirs(alt_dir, exist_ok=True)
        alt_three_p = os.path.join(alt_dir, "three.mat")
        v2_p = os.path.join(self.tmp, "out.mat.v2")
        for p in (three_p, one_p, alt_three_p, v2_p):
            _write_mat5_file(p, [_pack_mat5_matrix("Botlev", bot), _pack_mat5_matrix("Hsig", hs)])

        inp_p = os.path.join(self.tmp, "INPUT_p3_blk")
        with open(inp_p, "w", encoding="ascii") as f:
            f.write(
                "CGRID REG 0.0 0.0 0.0 20.0 20.0 2 2 CIRCLE 36 0.05 1.0 24\n"
                "BLOCK 'COMPGRID' NOHEAD 'three.mat' LAYOUT 3 BOTLEV HSIGN\n"
                "BLOCK 'COMPGRID' NOHEAD 'one.mat' LAYOUT 1 BOTLEV HSIGN\n"
                "BLOCK 'COMPGRID' NOHEAD 'out.mat.v2' LAYOUT 1 BOTLEV HSIGN\n"
            )

        # Pass-3 Blocker #2 repro: alt/three.mat MUST NOT inherit three.mat's LAYOUT 3 via basename!
        with self.assertRaisesRegex(ValueError, "basename fallback is refused"):
            export_swg_viz([{"mat": alt_three_p, "input": inp_p}], os.path.join(self.tmp, "p3_alt.json"))

        # Exact realpath three.mat -> PASSES
        p_ok = export_swg_viz([{"mat": three_p, "input": inp_p}], os.path.join(self.tmp, "p3_three.json"))
        self.assertEqual(p_ok["metadata"]["geometry_source"], "input_cgrid")

        # Non-.mat suffix file ('out.mat.v2') with LAYOUT 1 -> matched across ALL blocks and REFUSED!
        with self.assertRaisesRegex(ValueError, "LAYOUT 1"):
            export_swg_viz([{"mat": v2_p, "input": inp_p}], os.path.join(self.tmp, "p3_v2.json"))

        # Malformed BLOCKs MUST raise (never return None and hide a row-reversed block!)
        block_refusals: list[tuple[str, str, str]] = [
            ("blk_lay_real", "BLOCK 'COMPGRID' NOHEAD 'x.mat' LAYOUT 3. HSIGN\n", r"IDLA.*LEESEL INT"),
            ("blk_bare_fname", "BLOCK 'COMPGRID' 'x.mat' LAYOUT 3 HSIGN\n", r"expected NOHEAD/FILE/HEAD/PAPER"),
            ("blk_unquoted_sname", "BLOCK COMPGRID NOHEAD 'x.mat' LAYOUT 1 HSIGN\n", r"single-quoted string for SNAME"),
        ]
        for tag, content, pattern in block_refusals:
            p_in = os.path.join(self.tmp, f"INPUT_{tag}")
            with open(p_in, "w", encoding="ascii") as f:
                f.write(content)
            with self.assertRaisesRegex(ValueError, pattern, msg=f"Failed block refusal {tag}"):
                parse_swan_input(p_in)

        # Duplicate BLOCK writing same file (LAYOUT 3 + LAYOUT 1) -> REFUSED!
        inp_dup = os.path.join(self.tmp, "INPUT_dup_blk")
        with open(inp_dup, "w", encoding="ascii") as f:
            f.write(
                "CGRID REG 0.0 0.0 0.0 20.0 20.0 2 2 CIRCLE 36 0.05 1.0 24\n"
                "BLOCK 'COMPGRID' NOHEAD 'three.mat' LAYOUT 3 BOTLEV\n"
                "BLOCK 'COMPGRID' NOHEAD 'three.mat' LAYOUT 1 HSIGN\n"
            )
        with self.assertRaisesRegex(ValueError, "LAYOUT 1"):
            export_swg_viz([{"mat": three_p, "input": inp_dup}], os.path.join(self.tmp, "p3_dup.json"))

    def test_p3_consortium_input_same_class_traps(self) -> None:
        # 1. READINP BOTTOM 'b' 1 0 FREE (omitted FAC -> 1.0, IDLA -> 1, NOT 4!)
        inp_rb = os.path.join(self.tmp, "INPUT_rb")
        with open(inp_rb, "w", encoding="ascii") as f:
            f.write(
                "GRID 0. 0. 0. 20. 20. 2 2 CIRCLE 36 0.05 1.0 24\n"
                "INPGRID BOTTOM 0. 0. 0. 2 2 10. 10. EXC -999.\n"
                "READINP BOTTOM 'b' 1 0 FREE\n"
                "BLOCK 'COMPGRID' NOHEAD 'rb.mat' LAYOUT 3 HSIGN\n"
            )
        meta_rb = parse_swan_input(inp_rb)
        self.assertEqual(meta_rb["bottom_idla"], 1)
        self.assertAlmostEqual(meta_rb["bottom_fac"], 1.0, places=6)
        self.assertEqual(meta_rb["cgrid"]["nx"], 3)
        self.assertEqual(meta_rb["bottom_grid"]["nx"], 3)

        # End-to-end check that idla=1 (North->South) from READINP BOTTOM is actually used (NOT flipped to 4!)
        bot_ns_p = os.path.join(self.tmp, "b_ns.bot")
        with open(bot_ns_p, "w", encoding="ascii") as f:
            # File row 0 = North (j=2) = 30m, row 1 (j=1) = 20m, row 2 = South (j=0) = 10m
            f.write("30.0 30.0 30.0\n20.0 20.0 20.0\n10.0 10.0 10.0\n")
        mat_rb = os.path.join(self.tmp, "rb.mat")
        _write_mat5_file(mat_rb, [_pack_mat5_matrix("Hsig", [[1.0] * 3 for _ in range(3)])])
        p_rb = export_swg_viz(
            [{"mat": mat_rb, "input": inp_rb}],
            os.path.join(self.tmp, "p3_rb.json"),
            bottom_path=bot_ns_p,
        )
        bot_dec = decode_quant(p_rb["static"]["bathymetry_m"], 9)
        self.assertAlmostEqual(bot_dec[0], 10.0, places=2)  # j=0 South
        self.assertAlmostEqual(bot_dec[6], 30.0, places=2)  # j=2 North

        # 2. --bottom without READINP BOTTOM and without --idla when MAT lacks Botlev/Depth -> REFUSED!
        inp_no_rb = os.path.join(self.tmp, "INPUT_no_rb")
        with open(inp_no_rb, "w", encoding="ascii") as f:
            f.write(
                "CGRID 0. 0. 0. 20. 20. 2 2 CIRCLE 36 0.05 1.0 24\n"
                "BLOCK 'COMPGRID' NOHEAD 'rb.mat' LAYOUT 3 HSIGN\n"
            )
        with self.assertRaisesRegex(ValueError, "Explicit --idla"):
            export_swg_viz(
                [{"mat": mat_rb, "input": inp_no_rb}],
                os.path.join(self.tmp, "p3_noidla.json"),
                bottom_path=bot_ns_p,
            )

        # 3. Transposed INPGRID BOTTOM (20x10 vs CGRID 10x20) with --bottom -> REFUSED!
        nx_t, ny_t = 10, 20
        xp_t, yp_t = _make_xy_grids(nx_t, ny_t, 10.0, 10.0)
        mat_t = os.path.join(self.tmp, "transp.mat")
        _write_mat5_file(
            mat_t,
            [
                _pack_mat5_matrix("Xp", xp_t),
                _pack_mat5_matrix("Yp", yp_t),
                _pack_mat5_matrix("Hsig", [[1.0] * nx_t for _ in range(ny_t)]),
            ],
        )
        bot_t_p = os.path.join(self.tmp, "transp.bot")
        with open(bot_t_p, "w", encoding="ascii") as f:
            f.write(" ".join(["10.0"] * (nx_t * ny_t)) + "\n")
        inp_t = os.path.join(self.tmp, "INPUT_transp")
        with open(inp_t, "w", encoding="ascii") as f:
            f.write(
                "CGRID 0. 0. 0. 90. 190. 9 19 CIRCLE 36 0.05 1.0 24\n"
                "INPGRID BOTTOM 0. 0. 0. 19 9 10. 10.\n"
                "READINP BOTTOM 1. 'transp.bot' 3 0 FREE\n"
            )
        with self.assertRaisesRegex(ValueError, r"INPGRID BOTTOM dimensions \(20x10\)"):
            export_swg_viz(
                [{"mat": mat_t, "input": inp_t}],
                os.path.join(self.tmp, "p3_transp.json"),
                bottom_path=bot_t_p,
            )

        # 4. INPGRID WLEV / READINP WLEV -> REFUSED!
        xp3, yp3 = _make_xy_grids(3, 3, 10.0, 10.0)
        mat3 = os.path.join(self.tmp, "m3.mat")
        _write_mat5_file(
            mat3,
            [
                _pack_mat5_matrix("Xp", xp3),
                _pack_mat5_matrix("Yp", yp3),
                _pack_mat5_matrix("Botlev", [[10.0] * 3 for _ in range(3)]),
                _pack_mat5_matrix("Hsig", [[1.0] * 3 for _ in range(3)]),
            ],
        )
        inp_wlev = os.path.join(self.tmp, "INPUT_wlev")
        with open(inp_wlev, "w", encoding="ascii") as f:
            f.write("INPGRID WLEV 0. 0. 0. 2 2 10. 10.\n")
        with self.assertRaisesRegex(ValueError, "INPGRID/READINP WLEV"):
            export_swg_viz([{"mat": mat3, "input": inp_wlev}], os.path.join(self.tmp, "p3_wlev.json"))

        # 5. Deck scope: STOP stops parsing; SET/BLOCK/CGRID after COMP -> REFUSED!
        inp_stop = os.path.join(self.tmp, "INPUT_stop")
        with open(inp_stop, "w", encoding="ascii") as f:
            f.write("SET LEVEL 0.30\nCOMPUTE\nSTOP\nSET LEVEL 9.99\nSET 3*0.5\n")
        self.assertAlmostEqual(parse_swan_input(inp_stop)["wlev_m"], 0.30, places=6)

        inp_after_comp = os.path.join(self.tmp, "INPUT_after_comp")
        with open(inp_after_comp, "w", encoding="ascii") as f:
            f.write("SET LEVEL 0.30\nCOMPUTE\nSET LEVEL 0.90\nSTOP\n")
        with self.assertRaisesRegex(ValueError, "after COMPUTE"):
            parse_swan_input(inp_after_comp)

        # 6. COORD without CART/SPHE, CGRID CURV/UNSTRUC, WIND+INPGRID WIND, malformed WIND -> REFUSED!
        more_refusals: list[tuple[str, str, str]] = [
            ("coord_bare", "COORD\n", r"CARTESIAN or SPHERICAL"),
            ("cgrid_curv", "CGRID CURVILINEAR 10 10 CIRCLE 36 0.05 1.0 24\n", r"CGRID CURVILINEAR"),
            ("cgrid_unstruc", "CGRID UNSTRUCTURED CIRCLE 36 0.05 1.0 24\n", r"CGRID UNSTRUCTURED"),
            ("wind_plus_inpg", "INPGRID WIND 0. 0. 0. 2 2 10. 10.\nWIND 12. 90.\n", r"combines uniform WIND"),
            ("wind_extra", "WIND 12. 90. 0. EXTRA\n", r"unexpected or out-of-order.*'EXTRA'"),
        ]
        for tag, content, pattern in more_refusals:
            p_in = os.path.join(self.tmp, f"INPUT_{tag}")
            with open(p_in, "w", encoding="ascii") as f:
                f.write(content)
            with self.assertRaisesRegex(ValueError, pattern, msg=f"Failed refusal {tag}"):
                parse_swan_input(p_in)

    def test_p4_inp_read_prefixes_include_and_watlev_override(self) -> None:
        nx, ny = 3, 3
        xp, yp = _make_xy_grids(nx, ny, 10.0, 10.0)
        bot = [[10.0] * nx for _ in range(ny)]
        hs = [[1.5] * nx for _ in range(ny)]
        wat = [[0.30] * nx for _ in range(ny)]
        mat_p = os.path.join(self.tmp, "p4.mat")
        _write_mat5_file(
            mat_p,
            [
                _pack_mat5_matrix("Xp", xp),
                _pack_mat5_matrix("Yp", yp),
                _pack_mat5_matrix("Botlev", bot),
                _pack_mat5_matrix("Hsig", hs),
                _pack_mat5_matrix("Watlev", wat),
            ],
        )

        # P4-1: INP GRID WLEV and READ WL prefixes -> detected and refused on export!
        inp_igw = os.path.join(self.tmp, "INPUT_inp_grid_wlev")
        with open(inp_igw, "w", encoding="ascii") as f:
            f.write("INP GRID WLEV 0. 0. 0. 2 2 10. 10.\n")
        self.assertTrue(parse_swan_input(inp_igw)["has_inpgrid_wlev"])
        with self.assertRaisesRegex(ValueError, "INPGRID/READINP WLEV"):
            export_swg_viz([{"mat": mat_p, "input": inp_igw}], os.path.join(self.tmp, "p4_igw.json"))

        inp_rwl = os.path.join(self.tmp, "INPUT_read_wl")
        with open(inp_rwl, "w", encoding="ascii") as f:
            f.write("READ WL 1. 'wl' 3 0 FREE\n")
        self.assertTrue(parse_swan_input(inp_rwl)["has_readinp_wlev"])
        with self.assertRaisesRegex(ValueError, "INPGRID/READINP WLEV"):
            export_swg_viz([{"mat": mat_p, "input": inp_rwl}], os.path.join(self.tmp, "p4_rwl.json"))

        # P4-1: INP GRID BOT + READ BOT parsed cleanly; INP GRID WX + WIND, READ COOR, post-COMP INP/READ refused!
        inp_igb = os.path.join(self.tmp, "INPUT_inp_grid_bot")
        with open(inp_igb, "w", encoding="ascii") as f:
            f.write("INP GRID BOT 0. 0. 0. 2 2 10. 10.\nREAD BOT 'b' 1 0 FREE\n")
        m_igb = parse_swan_input(inp_igb)
        self.assertEqual(m_igb["bottom_grid"]["nx"], 3)
        self.assertEqual(m_igb["bottom_idla"], 1)

        p4_parse_refusals: list[tuple[str, str, str]] = [
            ("inp_wx_wind", "INP GRID WX 0. 0. 0. 2 2 10. 10.\nWIND 12. 90.\n", r"combines uniform WIND"),
            ("read_coor", "READ COOR 1. 'c.grd' 1 0 FREE\n", r"READ COOR"),
            ("post_comp_inp", "COMPUTE\nINP GRID BOT 0. 0. 0. 2 2 10. 10.\n", r"after COMPUTE"),
            ("post_comp_read", "COMPUTE\nREAD WL 1. 'wl' 3 0 FREE\n", r"after COMPUTE"),
            # P4-2: INCLUDE / INCL before STOP refused!
            ("include_full", "SET LEVEL 0.30\nINCLUDE 'params'\nCOMPUTE\nSTOP\n", r"INCLUDE directives"),
            ("include_abbrev", "SET LEVEL 0.30\nINCL 'params'\nSTOP\n", r"INCLUDE directives"),
        ]
        for tag, content, pattern in p4_parse_refusals:
            p_in = os.path.join(self.tmp, f"INPUT_p4_{tag}")
            with open(p_in, "w", encoding="ascii") as f:
                f.write(content)
            with self.assertRaisesRegex(ValueError, pattern, msg=f"Failed P4 refusal {tag}"):
                parse_swan_input(p_in)

        # P4-2 positive: INCLUDE after STOP is ignored per SWAN deck scope
        inp_inc_after = os.path.join(self.tmp, "INPUT_p4_inc_after_stop")
        with open(inp_inc_after, "w", encoding="ascii") as f:
            f.write("SET LEVEL 0.30\nCOMPUTE\nSTOP\nINCLUDE 'ignored'\n")
        self.assertAlmostEqual(parse_swan_input(inp_inc_after)["wlev_m"], 0.30, places=6)

        # P4-3: Watlev=0.30 + INPUT SET LEVEL 4.0 + CLI --wlev 0.30 MUST STILL FAIL CLOSED!
        inp_lvl4 = os.path.join(self.tmp, "INPUT_p4_lvl4")
        with open(inp_lvl4, "w", encoding="ascii") as f:
            f.write("SET LEVEL 4.0\n")
        with self.assertRaisesRegex(ValueError, r"Watlev.*conflicts with INPUT SET LEVEL"):
            export_swg_viz(
                [{"mat": mat_p, "input": inp_lvl4, "wlev": 0.30}],
                os.path.join(self.tmp, "p4_override_hide.json"),
            )

        # P4-3: Watlev=0.30 + INPUT SET LEVEL 0.30 + CLI --wlev 4.0 MUST FAIL CLOSED!
        inp_lvl03 = os.path.join(self.tmp, "INPUT_p4_lvl03")
        with open(inp_lvl03, "w", encoding="ascii") as f:
            f.write("SET LEVEL 0.30\n")
        with self.assertRaisesRegex(ValueError, r"Watlev.*conflicts with CLI --wlev"):
            export_swg_viz(
                [{"mat": mat_p, "input": inp_lvl03, "wlev": 4.0}],
                os.path.join(self.tmp, "p4_cli_bad.json"),
            )

        # P4-3 positive: Watlev=0.30 + INPUT SET LEVEL 0.30 + CLI --wlev 0.30 -> PASSES
        p_ok = export_swg_viz(
            [{"mat": mat_p, "input": inp_lvl03, "wlev": 0.30}],
            os.path.join(self.tmp, "p4_ok.json"),
        )
        self.assertAlmostEqual(p_ok["scenarios"][0]["wlev_m"], 0.30, places=6)


if __name__ == "__main__":
    unittest.main()
