"""CLI entry point for `python3 -I -B -m swg_viz {export,validate,selftest}`."""

import argparse
import os
import sys
import unittest

if not __package__:
    _TOOLS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _TOOLS_DIR not in sys.path:
        sys.path.insert(0, _TOOLS_DIR)
    from swg_viz.export import export_swg_viz, parse_case_spec
    from swg_viz.validate import validate_swg_viz
else:
    from .export import export_swg_viz, parse_case_spec
    from .validate import validate_swg_viz


def _cmd_export(args: argparse.Namespace) -> int:
    cases: list[dict] = []
    if args.case:
        if args.mat:
            print("error: use either --mat (single case) or repeatable --case, not both", file=sys.stderr)
            return 2
        for raw in args.case:
            cases.append(parse_case_spec(raw))
    else:
        if not args.mat:
            print("error: provide --mat <file.mat> or at least one --case mat=<file.mat>...", file=sys.stderr)
            return 2
        spec_d: dict = {"mat": args.mat}
        if args.spec:
            spec_d["spec"] = args.spec
        if args.input:
            spec_d["input"] = args.input
        if args.id:
            spec_d["id"] = args.id
        if args.label:
            spec_d["label"] = args.label
        if args.frame is not None:
            spec_d["frame"] = args.frame
        if args.wlev is not None:
            spec_d["wlev"] = args.wlev
        if args.depmin is not None:
            spec_d["depmin"] = args.depmin
        spec_d["spec_loc"] = args.spec_loc
        if args.spec_time is not None:
            spec_d["spec_time"] = args.spec_time
        cases.append(spec_d)

    payload = export_swg_viz(
        cases,
        args.out,
        textures_dir=args.textures_dir,
        bottom_path=args.bottom,
        exc_val=args.exc_val,
        idla=args.idla,
        bottom_fac=args.bottom_fac,
        out_nx=args.out_nx,
        out_ny=args.out_ny,
        dx=args.dx,
        dy=args.dy,
        lx=args.lx,
        ly=args.ly,
        x0=args.x0,
        y0=args.y0,
        dir_convention=args.dir_convention,
        rho_kg_m3=args.rho,
        grav_m_s2=args.grav,
        dataset_id=args.dataset_id,
        dataset_name=args.name,
        crs=args.crs,
        indent=args.indent,
    )
    size_b = os.path.getsize(args.out)
    g = payload["grid"]
    msg = (
        f"[swg_viz export] PASS: wrote {args.out} ({size_b / 1024:.1f} KiB) "
        f"grid={g['nx']}x{g['ny']} (native {g['native_nx']}x{g['native_ny']}) "
        f"scenarios={len(payload['scenarios'])} dir={payload['conventions']['dir_convention']}"
    )
    if args.textures_dir:
        msg += f" textures_dir={args.textures_dir}"
    print(msg)
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    ok, errs, report = validate_swg_viz(
        args.json_path,
        max_bytes=args.max_bytes,
        textures_dir=args.textures_dir,
    )
    if not ok:
        print(f"[swg_viz validate] FAIL ({len(errs)} error(s)):", file=sys.stderr)
        for err in errs[:50]:
            print(f"  - {err}", file=sys.stderr)
        return 1
    sc_summary = ", ".join(
        f"{s['id']}(wet={s.get('wet_cells', 0)},hs_max={s.get('hs_max_m', 0.0):.3f}m)"
        for s in report["scenarios"]
    )
    print(
        f"[swg_viz validate] PASS: {args.json_path} ({report['size_bytes'] / 1024:.1f} KiB) "
        f"grid={report['nx']}x{report['ny']} scenarios={len(report['scenarios'])} [{sc_summary}]"
    )
    return 0


def _cmd_selftest(_args: argparse.Namespace) -> int:
    pkg_dir = os.path.dirname(os.path.abspath(__file__))
    tools_dir = os.path.dirname(pkg_dir)
    suite = unittest.defaultTestLoader.discover(
        start_dir=pkg_dir,
        pattern="test_*.py",
        top_level_dir=tools_dir,
    )
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    if result.wasSuccessful() and result.testsRun > 0:
        print(f"[swg_viz selftest] PASS ({result.testsRun} tests)")
        return 0
    return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="swg_viz",
        description="Generic SWAN 41.51 / SWAN_GPU to SWG-VIZ/1 3D visualization bridge.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # export
    p_exp = sub.add_parser("export", help="Convert SWAN .mat (+ optional .spc/INPUT/bottom) to SWG-VIZ/1")
    p_exp.add_argument("--mat", help="Path to SWAN MATLAB Level-5 (.mat) block output")
    p_exp.add_argument("--spec", help="Optional SWAN SPECOUT SPEC2D ASCII file (.spc)")
    p_exp.add_argument("--input", help="Optional SWAN INPUT file for SET/CGRID/INPGRID metadata")
    p_exp.add_argument("--id", help="Scenario identifier (single-case mode)")
    p_exp.add_argument("--label", help="Human-readable scenario label (single-case mode)")
    p_exp.add_argument(
        "--frame",
        help="Nonstationary .mat frame selector (timestamp YYYYMMDD_HHMMSS, 0-based index, or 'all')",
    )
    p_exp.add_argument("--wlev", type=float, help="Water level override in metres")
    p_exp.add_argument("--depmin", type=float, help="Minimum depth threshold override in metres")
    p_exp.add_argument("--spec-loc", type=int, default=0, help="0-based location index in --spec (default: 0)")
    p_exp.add_argument(
        "--spec-time",
        type=int,
        default=None,
        help="0-based time index in time-coded --spec (default: 0, or matches frame index)",
    )
    p_exp.add_argument(
        "--case",
        action="append",
        help=(
            "Repeatable multi-case spec: "
            "mat=<path>[,spec=<path>][,input=<path>][,id=<id>][,label=<text>]"
            "[,wlev=<m>][,depmin=<m>][,frame=<sel>][,spec_loc=<idx>][,spec_time=<idx>]"
        ),
    )
    p_exp.add_argument("--out", required=True, help="Output SWG-VIZ/1 JSON path")
    p_exp.add_argument(
        "--textures-dir",
        help="Optional directory to write lossless 16-bit/8-bit PNG texture pack + textures_manifest.json",
    )
    p_exp.add_argument("--bottom", help="Optional SWAN ASCII bathymetry file (.bot)")
    p_exp.add_argument(
        "--exc-val",
        type=float,
        default=None,
        help="Exception value in --bottom (default: INPUT EXC or -999.0)",
    )
    p_exp.add_argument(
        "--idla",
        type=int,
        choices=(1, 3, 4),
        default=None,
        help="SWAN READINP layout code for --bottom: 1 (North->South), 3 or 4 (South->North; defaults to INPUT READINP BOTTOM, SWAN default 1)",
    )
    p_exp.add_argument(
        "--bottom-fac",
        type=float,
        default=None,
        help="Multiplier for non-exception --bottom values (default: INPUT READINP fac or 1.0)",
    )
    p_exp.add_argument("--out-nx", type=int, default=None, help="Resampled output width (default: native nx)")
    p_exp.add_argument("--out-ny", type=int, default=None, help="Resampled output height (default: native ny)")
    p_exp.add_argument("--dx", type=float, default=None, help="Explicit grid spacing dx in metres")
    p_exp.add_argument("--dy", type=float, default=None, help="Explicit grid spacing dy in metres")
    p_exp.add_argument("--lx", type=float, default=None, help="Explicit domain length lx in metres")
    p_exp.add_argument("--ly", type=float, default=None, help="Explicit domain length ly in metres")
    p_exp.add_argument("--x0", type=float, default=None, help="Explicit origin x0 in metres")
    p_exp.add_argument("--y0", type=float, default=None, help="Explicit origin y0 in metres")
    p_exp.add_argument(
        "--dir-convention",
        choices=("nautical", "cartesian"),
        default=None,
        help="Override directional convention (default: from INPUT, SPEC2D, or cartesian)",
    )
    p_exp.add_argument(
        "--rho",
        type=float,
        default=None,
        help="Water density kg/m^3 for EnDens spectra / INRHOG=1 scaling (SWAN default: 1025.0)",
    )
    p_exp.add_argument(
        "--grav",
        type=float,
        default=None,
        help="Gravitational acceleration m/s^2 for EnDens spectra / INRHOG=1 scaling (SWAN default: 9.81)",
    )
    p_exp.add_argument("--dataset-id", help="Optional dataset identifier in metadata")
    p_exp.add_argument("--name", help="Optional human-readable dataset name in metadata")
    p_exp.add_argument("--crs", help="Optional coordinate reference system string (e.g. EPSG:32630)")
    p_exp.add_argument("--indent", type=int, default=None, help="Optional JSON pretty-print indent")

    # validate
    p_val = sub.add_parser("validate", help="Strictly validate a SWG-VIZ/1 JSON file (+ optional textures dir)")
    p_val.add_argument("json_path", help="Path to SWG-VIZ/1 JSON file")
    p_val.add_argument("--max-bytes", type=int, default=None, help="Optional maximum JSON file size in bytes")
    p_val.add_argument("--textures-dir", default=None, help="Optional textures directory to validate")

    # selftest
    sub.add_parser("selftest", help="Run the built-in self-test suite")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "export":
            return _cmd_export(args)
        if args.command == "validate":
            return _cmd_validate(args)
        if args.command == "selftest":
            return _cmd_selftest(args)
    except (OSError, ValueError) as exc:
        print(f"[swg_viz {args.command}] ERROR: {exc}", file=sys.stderr)
        return 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
