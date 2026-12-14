#!/usr/bin/env python3
"""Generate publication-grade vector SVG and high-DPI PNG benchmark charts for SWAN_GPU.

Reads strictly verified measured [M] data from docs/site/data/benchmarks.json using
tests.lib.swg_evidence.load_strict (standard library only, works under `python3 -I`).
Zero matplotlib or third-party dependencies. Fails closed if PNG rasterization or PNG
integrity validation fails.
"""
import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
import struct  # noqa: E402
import subprocess  # noqa: E402
import xml.etree.ElementTree as ET  # noqa: E402
import zlib  # noqa: E402
from xml.sax.saxutils import escape  # noqa: E402

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SITE_DIR = os.path.dirname(SCRIPT_DIR)
REPO_ROOT = os.path.dirname(os.path.dirname(SITE_DIR))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from tests.lib.swg_evidence import is_exact_num, load_strict  # noqa: E402

DATA_PATH = os.path.join(SITE_DIR, "data", "benchmarks.json")
OUT_DIR = os.path.join(SITE_DIR, "assets", "charts")

FONT_SANS = "DejaVu Sans, Liberation Sans, Inter, Segoe UI, Helvetica, Arial, sans-serif"
FONT_MONO = "DejaVu Sans Mono, Liberation Mono, Consolas, monospace"

# Clean oceanic scientific palette (high contrast on crisp white card in GitHub light & dark mode)
C_BG = "#FFFFFF"
C_BORDER = "#CBD5E1"
C_SURFACE = "#F8FAFC"
C_ROW_ALT = "#F1F5F9"
C_TEXT = "#0F172A"
C_SUB = "#475569"
C_MUTED = "#64748B"
C_GRID = "#E2E8F0"
C_SM61 = "#0284C7"      # Ocean blue: GTX 1080 Ti (sm_61, gpu-validated)
C_SM61_DARK = "#0369A1"
C_SM120 = "#059669"     # Deep emerald: RTX 5090 (sm_120, pre-seal dev)
C_SM120_DARK = "#047857"
C_INDIGO = "#4F46E5"    # Operational / scale accent
C_INDIGO_BG = "#EEF2FF"
C_GREEN_BG = "#ECFDF5"
C_GREEN_BORDER = "#A7F3D0"
C_BLUE_BG = "#F0F9FF"
C_BLUE_BORDER = "#BAE6FD"
C_AMBER = "#D97706"
C_AMBER_BG = "#FFFBEB"


def _fmt_s(sec):
    if sec >= 100.0:
        return f"{sec:.1f}s"
    if sec >= 10.0:
        return f"{sec:.1f}s"
    return f"{sec:.2f}s"


def _fmt_x(val):
    if val >= 1000.0:
        return f"{val:,.0f}\u00d7"
    if val >= 100.0:
        return f"{val:.0f}\u00d7"
    return f"{val:.1f}\u00d7"


class SvgBuilder:
    """Minimal deterministic SVG document builder with clean formatting."""

    def __init__(self, width, height, title, desc):
        self.w = width
        self.h = height
        self.parts = [
            '<?xml version="1.0" encoding="UTF-8"?>',
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" role="img" aria-label="{escape(title)}">',
            f"  <title>{escape(title)}</title>",
            f"  <desc>{escape(desc)}</desc>",
            "  <defs>",
            '    <linearGradient id="gradSm61" x1="0" y1="0" x2="1" y2="0">',
            '      <stop offset="0%" stop-color="#0369A1"/>',
            '      <stop offset="100%" stop-color="#0EA5E9"/>',
            "    </linearGradient>",
            '    <linearGradient id="gradSm120" x1="0" y1="0" x2="1" y2="0">',
            '      <stop offset="0%" stop-color="#047857"/>',
            '      <stop offset="100%" stop-color="#10B981"/>',
            "    </linearGradient>",
            '    <linearGradient id="gradIndigo" x1="0" y1="0" x2="1" y2="0">',
            '      <stop offset="0%" stop-color="#4338CA"/>',
            '      <stop offset="100%" stop-color="#6366F1"/>',
            "    </linearGradient>",
            '    <marker id="arrowHead" viewBox="0 0 10 10" refX="8.5" refY="5" '
            'markerWidth="7" markerHeight="7" orient="auto-start-reverse">',
            '      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#475569"/>',
            "    </marker>",
            "  </defs>",
            f'  <rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="12" '
            f'fill="{C_BG}" stroke="{C_BORDER}" stroke-width="1"/>',
        ]

    def raw(self, snippet):
        self.parts.append("  " + snippet)

    def rect(self, x, y, w, h, fill, rx=0, stroke=None, stroke_w=1, opacity=None):
        attrs = [f'x="{x:.1f}"', f'y="{y:.1f}"', f'width="{max(0.0, w):.1f}"',
                 f'height="{max(0.0, h):.1f}"', f'fill="{fill}"']
        if rx:
            attrs.append(f'rx="{rx}"')
        if stroke:
            attrs.append(f'stroke="{stroke}" stroke-width="{stroke_w}"')
        if opacity is not None:
            attrs.append(f'opacity="{opacity}"')
        self.raw("<rect " + " ".join(attrs) + "/>")

    def line(self, x1, y1, x2, y2, stroke=C_GRID, stroke_w=1, dash=None, marker_end=None):
        attrs = [f'x1="{x1:.1f}"', f'y1="{y1:.1f}"', f'x2="{x2:.1f}"', f'y2="{y2:.1f}"',
                 f'stroke="{stroke}"', f'stroke-width="{stroke_w}"']
        if dash:
            attrs.append(f'stroke-dasharray="{dash}"')
        if marker_end:
            attrs.append(f'marker-end="{marker_end}"')
        self.raw("<line " + " ".join(attrs) + "/>")

    def text(self, x, y, content, size=13, weight="400", fill=C_TEXT, anchor="start", font=FONT_SANS):
        self.raw(
            f'<text x="{x:.1f}" y="{y:.1f}" font-family="{font}" font-size="{size}" '
            f'font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">{escape(str(content))}</text>'
        )

    def pill(self, x, y, w, h, label, bg, border, fg, size=11.5, weight="700"):
        self.rect(x, y, w, h, fill=bg, rx=h / 2.0, stroke=border, stroke_w=1)
        self.text(x + w / 2.0, y + h / 2.0 + size * 0.35, label, size=size, weight=weight, fill=fg, anchor="middle")

    def header(self, title, subtitle, badge_text=None):
        self.text(32, 42, title, size=22, weight="700", fill=C_TEXT)
        self.text(32, 65, subtitle, size=13, weight="400", fill=C_SUB)
        if badge_text:
            bw = max(175, len(badge_text) * 7.6 + 28)
            self.pill(self.w - 32 - bw, 22, bw, 28, badge_text, C_GREEN_BG, C_GREEN_BORDER, C_SM120_DARK, size=11.5)
        self.line(32, 82, self.w - 32, 82, stroke=C_GRID, stroke_w=1)

    def render(self):
        return "\n".join(self.parts + ["</svg>", ""])


def build_speedup_single_run(data):
    """Chart 1: Two-panel single-run speedup (Panel A: Real Tenerife E2E; Panel B: Canonical B=1 sm_61 vs sm_120)."""
    rows = data["single_run"]
    real_rows = [r for r in rows if r["group"] == "Real Tenerife End-to-End"]
    canon_rows = [r for r in rows if r["group"] == "Canonical Full-Physics Kernel"]

    w, h = 1060, 680
    svg = SvgBuilder(
        w, h,
        "SWAN_GPU Single-Run Speedup vs Pristine Serial SWAN 41.51",
        "Measured strict-FP speedups across real Tenerife coastal basins and canonical SWAN benchmarks, all 0 bit diffs."
    )
    svg.header(
        "How Fast Is SWAN_GPU? (Single-Run Speedup vs Serial SWAN 41.51)",
        "Strict-FP measured [M] speedups against pristine serial SWAN 41.51 (gfortran -O) \u2014 every bar is bit-exact (0 diffs)",
        badge_text="0 BIT DIFFS \u00b7 STRICT FP"
    )

    # Legend bar
    lx = 32
    ly = 98
    svg.rect(lx, ly, 14, 12, "url(#gradSm61)", rx=3)
    svg.text(lx + 20, ly + 10.5, "GTX 1080 Ti (sm_61, gpu-validated)", size=12, weight="600", fill=C_TEXT)
    svg.rect(lx + 278, ly, 14, 12, "url(#gradSm120)", rx=3)
    svg.text(lx + 298, ly + 10.5, "RTX 5090 (sm_120, pre-seal dev run 82e536b)", size=12, weight="600", fill=C_TEXT)

    # --- Panel A: Real Tenerife End-to-End (Full process wall time, release/val swangpu vs serial) ---
    p1_top = 128
    label_x = 278
    bar_x0 = 292
    bar_x1 = 835
    bar_span = bar_x1 - bar_x0
    max_a = 32.0

    svg.rect(24, p1_top, w - 48, 258, fill=C_SURFACE, rx=8, stroke=C_GRID, stroke_w=1)
    svg.text(40, p1_top + 24, "A. Real Tenerife Operational Basins \u2014 Full End-to-End Process Wall Time (Fortran I/O + GPU Solve)",
             size=13, weight="700", fill=C_TEXT)

    grid_top_a = p1_top + 38
    row_h_a = 32
    grid_bot_a = grid_top_a + len(real_rows) * row_h_a
    for tick in (0, 5, 10, 15, 20, 25, 30):
        tx = bar_x0 + (tick / max_a) * bar_span
        svg.line(tx, grid_top_a, tx, grid_bot_a, stroke=C_GRID, stroke_w=1)
        svg.text(tx, grid_bot_a + 15, f"{tick}\u00d7", size=11, fill=C_MUTED, anchor="middle")

    for i, r in enumerate(real_rows):
        ry = grid_top_a + i * row_h_a
        cy = ry + row_h_a / 2.0
        mark = r["footnote_marker"]
        lbl = f"{r['label']}{mark}"
        svg.text(label_x, cy - 1.5, lbl, size=12, weight="600", fill=C_TEXT, anchor="end")
        svg.text(label_x, cy + 11.5, f"{r['grid']} \u00b7 {r['iters']} iters", size=10, fill=C_MUTED, anchor="end")
        bw = (r["sm61_speedup"] / max_a) * bar_span
        svg.rect(bar_x0, ry + 6, bw, 19, "url(#gradSm61)", rx=4)
        val_txt = f"{r['sm61_speedup']:.1f}\u00d7   ({_fmt_s(r['serial_s'])} \u2192 {_fmt_s(r['sm61_s'])})"
        svg.text(bar_x0 + bw + 10, cy + 4, val_txt, size=11.5, weight="700", fill=C_SM61_DARK)

    # --- Panel B: Canonical Full-Physics Kernel B=1 (GTX 1080 Ti vs RTX 5090 dev) ---
    p2_top = 402
    max_b = 125.0
    svg.rect(24, p2_top, w - 48, 210, fill=C_SURFACE, rx=8, stroke=C_GRID, stroke_w=1)
    svg.text(40, p2_top + 24, "B. Canonical Full-Physics Single-Run Kernel (B=1 Solve Time vs Pristine Serial SWAN 41.51)",
             size=13, weight="700", fill=C_TEXT)

    grid_top_b = p2_top + 38
    row_h_b = 48
    grid_bot_b = grid_top_b + len(canon_rows) * row_h_b
    for tick in (0, 20, 40, 60, 80, 100, 120):
        tx = bar_x0 + (tick / max_b) * bar_span
        svg.line(tx, grid_top_b, tx, grid_bot_b, stroke=C_GRID, stroke_w=1)
        svg.text(tx, grid_bot_b + 15, f"{tick}\u00d7", size=11, fill=C_MUTED, anchor="middle")

    for i, r in enumerate(canon_rows):
        ry = grid_top_b + i * row_h_b
        cy = ry + row_h_b / 2.0
        svg.text(label_x, cy - 3, r["label"], size=12, weight="600", fill=C_TEXT, anchor="end")
        svg.text(label_x, cy + 11, f"{r['grid']} \u00b7 serial {_fmt_s(r['serial_s'])}", size=10, fill=C_MUTED, anchor="end")
        bw61 = (r["sm61_speedup"] / max_b) * bar_span
        bw120 = (r["sm120_speedup"] / max_b) * bar_span
        svg.rect(bar_x0, ry + 6, bw61, 16, "url(#gradSm61)", rx=3)
        svg.text(bar_x0 + bw61 + 8, ry + 18, f"{r['sm61_speedup']:.1f}\u00d7 ({_fmt_s(r['sm61_s'])})",
                 size=11, weight="700", fill=C_SM61_DARK)
        svg.rect(bar_x0, ry + 25, bw120, 16, "url(#gradSm120)", rx=3)
        svg.text(bar_x0 + bw120 + 8, ry + 37, f"{r['sm120_speedup']:.1f}\u00d7 ({_fmt_s(r['sm120_s'])})",
                 size=11, weight="700", fill=C_SM120_DARK)

    # Footnotes
    svg.text(32, 634, "* Tenerife child runs timed at 40fe94f on no-DISSURF diagnostic copies (h01 parent verbatim); v2.0.0 verbatim DISSURF decks: 0 / 3,138,359 float diffs.",
             size=10.5, fill=C_MUTED)
    svg.text(32, 650, "+ Madsen (IBOT=3) & Collins (IBOT=2) VARFR timed at 40fe94f on the validation build (0 bit diffs); now gpu-validated (strict, sm_61 & sm_120) in v2.0.0.",
             size=10.5, fill=C_MUTED)
    svg.text(32, 666, "Source: docs/site/data/benchmarks.json (strict FP, max |\u0394Hs| = 0.000000 m against pinned serial SWAN 41.51 sha256 bbd80445...).",
             size=10.5, fill=C_MUTED)
    return svg.render()


def build_throughput_batched(data):
    """Chart 2: Operational 12x Nesting & Batched Inverse Bathymetry Throughput (KPI strip + log-scale speedup)."""
    rows = data["batched_throughput"]
    # Order by highest achieved speedup descending
    def _best(r):
        vals = [v for v in (r["sm61_speedup_serial"], r["sm120_speedup_serial"]) if is_exact_num(v)]
        return max(vals) if vals else 0.0
    ordered = sorted(rows, key=_best, reverse=True)

    w, h = 1060, 620
    svg = SvgBuilder(
        w, h,
        "SWAN_GPU Operational 12x Nesting and Batched Inverse Throughput",
        "Measured strict-FP batched speedups vs pristine serial SWAN 41.51 for operational nesting and inverse bathymetry."
    )
    svg.header(
        "Operational 12\u00d7 Nesting & Inverse Bathymetry Batch Throughput",
        "Measured strict-FP multi-case speedups vs serial SWAN 41.51 (all 0 bit diffs, zero loop allocations)",
        badge_text="11.05 s P4 \u00b7 UP TO 1,016\u00d7"
    )

    # Top 3 Hero KPI cards
    cards = [
        ("11.05 s", "Operational 12\u00d7 Parent\u2192Nest", "24 MAT-5s \u00b7 64.7\u00d7 serial \u00b7 13.2\u00d7 vs 16-rank MPI (1080 Ti)", C_INDIGO_BG, "#C7D2FE", C_INDIGO),
        ("28.2 ms/case", "Canairy Parent B=64 Batched", "1.80 s total \u00b7 1,016\u00d7 vs serial \u00b7 48k pts (RTX 5090 dev)", C_GREEN_BG, C_GREEN_BORDER, C_SM120_DARK),
        ("18.0 s / 10.1 s", "Inverse FIX-WD-5 B=64", "64 beds + warm-start + 11 ROI + finalists (1080 Ti / 5090)", C_BLUE_BG, C_BLUE_BORDER, C_SM61_DARK),
    ]
    cw = (w - 64 - 24) / 3.0
    for idx, (big, ttl, sub, bg, bdr, fg) in enumerate(cards):
        cx = 32 + idx * (cw + 12)
        svg.rect(cx, 96, cw, 78, fill=bg, rx=8, stroke=bdr, stroke_w=1)
        svg.text(cx + 14, 126, big, size=21, weight="700", fill=fg)
        svg.text(cx + 14, 146, ttl, size=12, weight="700", fill=C_TEXT)
        svg.text(cx + 14, 162, sub, size=10, fill=C_SUB)

    # Legend
    ly = 190
    svg.rect(32, ly, 14, 12, "url(#gradSm61)", rx=3)
    svg.text(52, ly + 10.5, "GTX 1080 Ti (sm_61)", size=11.5, weight="600", fill=C_TEXT)
    svg.rect(192, ly, 14, 12, "url(#gradSm120)", rx=3)
    svg.text(212, ly + 10.5, "RTX 5090 (sm_120 dev)", size=11.5, weight="600", fill=C_TEXT)
    svg.rect(368, ly, 14, 12, "url(#gradIndigo)", rx=3)
    svg.text(388, ly + 10.5, "Operational P4 (1080 Ti swg-serve)", size=11.5, weight="600", fill=C_TEXT)
    svg.text(w - 32, ly + 10.5, "Log10 Speedup Axis (10\u00d7 \u2014 2,000\u00d7 vs Serial SWAN 41.51)", size=11, weight="600", fill=C_MUTED, anchor="end")

    # Chart box
    top = 214
    label_x = 302
    bar_x0 = 316
    bar_x1 = 835
    bar_span = bar_x1 - bar_x0
    log_min = math.log10(10.0)
    log_max = math.log10(2000.0)

    def _x_of(val):
        lv = max(log_min, min(log_max, math.log10(val)))
        return bar_x0 + ((lv - log_min) / (log_max - log_min)) * bar_span

    row_h = 54
    chart_h = len(ordered) * row_h + 38
    svg.rect(24, top, w - 48, chart_h, fill=C_SURFACE, rx=8, stroke=C_GRID, stroke_w=1)

    grid_top = top + 12
    grid_bot = grid_top + len(ordered) * row_h
    for tick in (10, 25, 50, 100, 250, 500, 1000, 2000):
        tx = _x_of(tick)
        svg.line(tx, grid_top, tx, grid_bot, stroke=C_GRID, stroke_w=1)
        svg.text(tx, grid_bot + 16, f"{tick:,}\u00d7", size=10.5, fill=C_MUTED, anchor="middle")

    for i, r in enumerate(ordered):
        ry = grid_top + i * row_h
        if i % 2 == 1:
            svg.rect(30, ry, w - 60, row_h, fill=C_ROW_ALT, rx=4, opacity=0.55)
        cy = ry + row_h / 2.0
        svg.text(label_x, cy - 4, r["label"].replace("->", "\u2192"), size=12, weight="700", fill=C_TEXT, anchor="end")
        svg.text(label_x, cy + 11, r["sublabel"].replace("->", "\u2192"), size=10, fill=C_MUTED, anchor="end")

        has61 = is_exact_num(r["sm61_speedup_serial"])
        has120 = is_exact_num(r["sm120_speedup_serial"])
        if has61 and has120:
            bw61 = _x_of(r["sm61_speedup_serial"]) - bar_x0
            bw120 = _x_of(r["sm120_speedup_serial"]) - bar_x0
            svg.rect(bar_x0, ry + 8, bw61, 16, "url(#gradSm61)", rx=3)
            svg.text(bar_x0 + bw61 + 8, ry + 20,
                     f"{_fmt_x(r['sm61_speedup_serial'])} ({_fmt_s(r['sm61_wall_s'])}, {r['sm61_ms_per_case']:.0f} ms/case)",
                     size=10.8, weight="700", fill=C_SM61_DARK)
            svg.rect(bar_x0, ry + 28, bw120, 16, "url(#gradSm120)", rx=3)
            svg.text(bar_x0 + bw120 + 8, ry + 40,
                     f"{_fmt_x(r['sm120_speedup_serial'])} ({_fmt_s(r['sm120_wall_s'])}, {r['sm120_ms_per_case']:.0f} ms/case)",
                     size=10.8, weight="700", fill=C_SM120_DARK)
        elif has61:
            bw61 = _x_of(r["sm61_speedup_serial"]) - bar_x0
            svg.rect(bar_x0, ry + 16, bw61, 20, "url(#gradIndigo)", rx=4)
            extra = " (13.2\u00d7 vs 16-rank MPI)" if r["id"] == "p4_operational_12x" else ""
            svg.text(bar_x0 + bw61 + 8, ry + 30,
                     f"{_fmt_x(r['sm61_speedup_serial'])} ({_fmt_s(r['sm61_wall_s'])}, {r['sm61_ms_per_case']:.0f} ms/solve){extra}",
                     size=10.8, weight="700", fill=C_INDIGO)
        elif has120:
            bw120 = _x_of(r["sm120_speedup_serial"]) - bar_x0
            svg.rect(bar_x0, ry + 16, bw120, 20, "url(#gradSm120)", rx=4)
            svg.text(bar_x0 + bw120 + 8, ry + 30,
                     f"{_fmt_x(r['sm120_speedup_serial'])} ({_fmt_s(r['sm120_wall_s'])}, {r['sm120_ms_per_case']:.1f} ms/case)",
                     size=11, weight="700", fill=C_SM120_DARK)

    svg.text(32, 594, "Note: Pre-seal RTX 5090 inverse runs (FIX 10.1s / MART 101.9s wall, 22.0s cold @ 82e536b) predate the #37 3\u21921 host-RAM wave optimization.",
             size=10.5, fill=C_MUTED)
    svg.text(32, 609, "All workflows verified bit-exact (0 diffs vs serial SWAN 41.51) with cold finalist verification and 0 dynamic allocations in the solve loop.",
             size=10.5, fill=C_MUTED)
    return svg.render()


def build_fidelity_scorecard(data):
    """Chart 3: Visual bit-exact verification scorecard answering 'Is it identical to official SWAN 41.51?'."""
    items = data["fidelity_scorecard"]
    w, h = 1060, 565
    svg = SvgBuilder(
        w, h,
        "SWAN_GPU Bit-Exact Verification Scorecard vs Official SWAN 41.51",
        "Comprehensive strict-FP parity scorecard showing zero bit differences against pristine serial SWAN 41.51."
    )
    svg.header(
        "Is SWAN_GPU Identical to Official SWAN 41.51?",
        "Strict-FP verification against pristine serial SWAN 41.51 (gfortran -O, SHA-256 pinned tarball)",
        badge_text="BIT-EXACT VERIFIED"
    )

    # Column header strip
    y0 = 96
    svg.rect(28, y0, w - 56, 32, fill="#0F172A", rx=6)
    svg.text(72, y0 + 20.5, "VERIFICATION SUITE & SCOPE", size=11, weight="700", fill="#F8FAFC")
    svg.text(640, y0 + 20.5, "COVERAGE", size=11, weight="700", fill="#F8FAFC", anchor="middle")
    svg.text(880, y0 + 20.5, "ORACLE PARITY RESULT", size=11, weight="700", fill="#F8FAFC", anchor="middle")

    row_h = 60
    for i, item in enumerate(items):
        ry = y0 + 38 + i * row_h
        bg = C_BG if i % 2 == 0 else C_SURFACE
        svg.rect(28, ry, w - 56, row_h - 4, fill=bg, rx=6, stroke=C_GRID, stroke_w=1)

        # Green check circle
        cx, cy = 50, ry + (row_h - 4) / 2.0
        svg.raw(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="11" fill="{C_SM120}"/>')
        svg.raw(f'<path d="M {cx - 5:.1f} {cy:.1f} L {cx - 1.5:.1f} {cy + 3.5:.1f} L {cx + 5.5:.1f} {cy - 4:.1f}" '
                f'fill="none" stroke="#FFFFFF" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>')

        suite_lbl = item["suite"].replace("->", "\u2192")
        if item["id"] == "real_tenerife" and not suite_lbl.endswith("*"):
            suite_lbl += "*"
        svg.text(72, ry + 22, suite_lbl, size=13, weight="700", fill=C_TEXT)
        svg.text(72, ry + 41, item["detail"], size=11, fill=C_SUB)

        svg.text(640, ry + 32, item["metric_value"], size=12.5, weight="700", fill=C_SM61_DARK, anchor="middle")

        badge_lbl = item["diff_badge"].replace("|dHs|", "|\u0394Hs|")
        svg.pill(768, ry + 13, 224, 30, badge_lbl, C_GREEN_BG, C_GREEN_BORDER, C_SM120_DARK, size=12)

    # Bottom fail-closed guarantee callout
    by = y0 + 38 + len(items) * row_h + 6
    svg.rect(28, by, w - 56, 46, fill=C_BLUE_BG, rx=8, stroke=C_BLUE_BORDER, stroke_w=1)
    svg.text(46, by + 20, "Fail-Closed Guarantee:", size=12, weight="700", fill=C_SM61_DARK)
    svg.text(192, by + 20, "No silent approximations, no masking clamps, no runtime PTX JIT. Any unvalidated option cleanly runs",
             size=11.8, fill=C_TEXT)
    svg.text(46, by + 37, "SWAN 41.51's embedded Fortran solver (SWG_FALLBACK=cpu) or terminates explicitly (SWG_FALLBACK=none).",
             size=11.8, fill=C_TEXT)
    svg.text(32, h - 10, "* 5 child runs (3 basins) timed at 40fe94f on no-DISSURF copies; + Madsen/Collins VARFR timed on the validation build, now gpu-validated (v2.0.0).",
             size=9.8, fill=C_MUTED)
    return svg.render()


def build_vram_and_architecture(data):
    """Chart 4: Memory-Lean VRAM Footprint + 4-Stage Single-Source Architecture Flow."""
    profs = data["vram_profiles"]
    w, h = 1060, 620
    svg = SvgBuilder(
        w, h,
        "SWAN_GPU VRAM Footprint and Single-Source Architecture",
        "Measured VRAM footprints across Tenerife basins, 1M-point R1 scale, and operational 12x nesting, plus solver pipeline."
    )
    svg.header(
        "Memory-Lean VRAM Budget & Single-Source Architecture",
        "Static pre-allocated arenas with 0 allocations inside the solve loop (13/13/13 allocs across P4 runs)",
        badge_text="0 LOOP ALLOCS \u00b7 AOT CUDA"
    )

    # --- Top Panel: VRAM Budget Bars ---
    top = 96
    label_x = 270
    bar_x0 = 284
    bar_x1 = 920
    bar_span = bar_x1 - bar_x0
    max_gb = 12.0

    svg.rect(24, top, w - 48, 286, fill=C_SURFACE, rx=8, stroke=C_GRID, stroke_w=1)
    svg.text(40, top + 24, "A. Measured Peak VRAM Allocation (GB) \u2014 Single Basins, 1M-Point R1 Scale & Operational 12\u00d7 Nesting",
             size=13, weight="700", fill=C_TEXT)

    grid_top = top + 40
    row_h = 31
    grid_bot = grid_top + len(profs) * row_h

    for tick in (0, 2, 4, 6, 8, 10, 12):
        tx = bar_x0 + (tick / max_gb) * bar_span
        svg.line(tx, grid_top, tx, grid_bot, stroke=C_GRID, stroke_w=1)
        svg.text(tx, grid_bot + 16, f"{tick} GB", size=10.5, fill=C_MUTED, anchor="middle")

    # R1 Budget (7.2 GB) & GTX 1080 Ti (11.0 GB) vertical markers
    x_r1 = bar_x0 + (7.2 / max_gb) * bar_span
    svg.line(x_r1, grid_top - 4, x_r1, grid_bot + 2, stroke=C_AMBER, stroke_w=1.8, dash="5,4")
    svg.text(x_r1 + 5, grid_top + 10, "R1 Cap: 7.2 GB", size=10.5, weight="700", fill=C_AMBER)

    x_1080 = bar_x0 + (11.0 / max_gb) * bar_span
    svg.line(x_1080, grid_top - 4, x_1080, grid_bot + 2, stroke=C_SUB, stroke_w=1.5, dash="3,3")
    svg.text(x_1080 - 6, grid_top + 10, "1080 Ti (11 GB)", size=10.5, weight="700", fill=C_SUB, anchor="end")

    for i, p in enumerate(profs):
        ry = grid_top + i * row_h
        cy = ry + row_h / 2.0
        svg.text(label_x, cy + 4, p["label"], size=11.8, weight="600", fill=C_TEXT, anchor="end")
        bw = max(4.0, (p["vram_gb"] / max_gb) * bar_span)
        fill = "url(#gradSm61)" if p["category"] == "Single Basin" else "url(#gradIndigo)"
        txt_c = C_SM61_DARK if p["category"] == "Single Basin" else C_INDIGO
        svg.rect(bar_x0, ry + 6, bw, 18, fill, rx=3)
        gb_lbl = f"{p['vram_gb']:.2f} GB" if p["vram_gb"] >= 0.1 else f"{p['vram_gb']:.3f} GB"
        if bw > 140.0:
            svg.text(bar_x0 + bw - 10, cy + 4, gb_lbl, size=11.5, weight="700", fill="#FFFFFF", anchor="end")
        else:
            svg.text(bar_x0 + bw + 8, cy + 4, gb_lbl, size=11.5, weight="700", fill=txt_c)

    # --- Bottom Panel: Architecture Flow ---
    a_top = 398
    svg.rect(24, a_top, w - 48, 200, fill=C_SURFACE, rx=8, stroke=C_GRID, stroke_w=1)
    svg.text(40, a_top + 24, "B. Single-Source Ahead-of-Time Architecture (Drop-In Fortran Host + Persistent Batch / Serve Core)",
             size=13, weight="700", fill=C_TEXT)

    boxes = [
        (44,  a_top + 46, 210, 92, C_BG, C_BORDER, C_TEXT,
         "1. SWAN 41.51 Front End", "Pristine INPUT parser,", "grids, boundaries, nesting", "ISO_C_BINDING ABI (swg.h)"),
        (292, a_top + 46, 210, 92, C_BLUE_BG, C_BLUE_BORDER, C_SM61_DARK,
         "2. Fail-Closed Feature Gate", "features.yaml + slice rules", "Verifies reachable options", "before device dispatch"),
        (540, a_top + 46, 232, 92, C_INDIGO_BG, "#C7D2FE", C_INDIGO,
         "3. libswg AOT Core", "CUDA / CPU single-source", "Exact-order level-scheduled", "Gauss-Seidel \u00b7 0-spill SMEM"),
        (810, a_top + 46, 206, 92, C_GREEN_BG, C_GREEN_BORDER, C_SM120_DARK,
         "4. Bit-Exact Outputs", "SWAN .mat / .tab / .spc / .hot", "Direct VRAM ROI (12 qty)", "swg-serve MAT-5 & DLPack"),
    ]
    for bx, by, bw, bh, bg, bdr, hc, t0, l1, l2, l3 in boxes:
        svg.rect(bx, by, bw, bh, fill=bg, rx=8, stroke=bdr, stroke_w=1.4)
        svg.text(bx + 12, by + 23, t0, size=12, weight="700", fill=hc)
        svg.text(bx + 12, by + 44, l1, size=11, fill=C_TEXT)
        svg.text(bx + 12, by + 61, l2, size=11, fill=C_SUB)
        svg.text(bx + 12, by + 79, l3, size=10.5, weight="600", fill=hc)

    # Connecting arrows between main boxes
    for x1, x2 in ((254, 290), (502, 538), (772, 808)):
        ym = a_top + 92
        svg.line(x1, ym, x2, ym, stroke=C_SUB, stroke_w=2, marker_end="url(#arrowHead)")

    # Fallback branch below Box 2
    svg.line(397, a_top + 138, 397, a_top + 156, stroke=C_AMBER, stroke_w=1.8, marker_end="url(#arrowHead)")
    svg.rect(220, a_top + 158, 326, 28, fill=C_AMBER_BG, rx=6, stroke="#FCD34D", stroke_w=1.2)
    svg.text(383, a_top + 176, "Unvalidated option \u2192 SWAN Fortran fallback or abort",
             size=10.5, weight="700", fill="#92400E", anchor="middle")

    # Persistent batch note under Box 3-4
    svg.rect(560, a_top + 158, 456, 28, fill=C_BG, rx=6, stroke=C_BORDER, stroke_w=1)
    svg.text(788, a_top + 176, "Persistent: swg-serve (12\u00d7 nesting) & FullPhysEngine (B=64\u2013100 inverse)",
             size=10.5, weight="600", fill=C_SUB, anchor="middle")
    return svg.render()


def verify_png_basic(png_path):
    """Fail-closed PNG signature, chunk CRC, zero metadata text chunk, and IEND validation."""
    with open(png_path, "rb") as f:
        raw = f.read()
    if len(raw) < 33 or raw[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"{os.path.basename(png_path)}: invalid PNG signature")
    pos = 8
    seen_ihdr = False
    seen_idat = False
    seen_iend = False
    while pos + 12 <= len(raw):
        length = struct.unpack(">I", raw[pos:pos + 4])[0]
        ctype = raw[pos + 4:pos + 8]
        end = pos + 8 + length
        if end + 4 > len(raw):
            raise ValueError(f"{os.path.basename(png_path)}: truncated chunk {ctype!r}")
        payload = raw[pos + 8:end]
        crc_want = struct.unpack(">I", raw[end:end + 4])[0]
        if (zlib.crc32(ctype + payload) & 0xFFFFFFFF) != crc_want:
            raise ValueError(f"{os.path.basename(png_path)}: CRC mismatch in {ctype!r}")
        if ctype in (b"tEXt", b"zTXt", b"iTXt"):
            raise ValueError(f"{os.path.basename(png_path)}: unexpected PNG metadata chunk {ctype.decode('ascii')}")
        if ctype == b"IHDR":
            if seen_ihdr or length != 13:
                raise ValueError(f"{os.path.basename(png_path)}: invalid/duplicate IHDR")
            seen_ihdr = True
        elif ctype == b"IDAT":
            seen_idat = True
        elif ctype == b"IEND":
            if length != 0 or end + 4 != len(raw):
                raise ValueError(f"{os.path.basename(png_path)}: invalid IEND or trailing bytes")
            seen_iend = True
            break
        pos = end + 4
    if not (seen_ihdr and seen_idat and seen_iend):
        raise ValueError(f"{os.path.basename(png_path)}: incomplete PNG structure")


def render_png_required(svg_path, png_path):
    """Rasterize SVG to crisp PNG using ImageMagick (`magick`); fail closed if unavailable or invalid."""
    magick = shutil.which("magick")
    if not magick:
        raise RuntimeError("ImageMagick 'magick' not found in PATH (PNG rasterization is required)")
    cmd = [
        magick, "-background", "white", "-density", "144", svg_path,
        "-strip", "-define", "png:exclude-chunk=tEXt,zTXt,iTXt,date,time",
        "-define", "png:compression-level=9", png_path,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not os.path.isfile(png_path):
        raise RuntimeError(f"magick failed for {os.path.basename(svg_path)} (rc={res.returncode}): {res.stderr.strip()}")
    verify_png_basic(png_path)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Generate SWAN_GPU legacy benchmark SVG + PNG charts.")
    ap.add_argument("--data", default=DATA_PATH, help="Path to benchmarks.json")
    ap.add_argument("--out-dir", default=OUT_DIR, help="Output directory for SVG/PNG charts")
    ap.add_argument("--only", default="", help="Optional comma-separated chart stems to render")
    ap.add_argument("--svg-only", action="store_true",
                    help="Emit validated SVGs only (explicit CI mode; default requires magick PNG rasterization)")
    args = ap.parse_args(argv)

    data = load_strict(os.path.abspath(args.data))
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    builders = [
        ("speedup_single_run", build_speedup_single_run),
        ("throughput_batched", build_throughput_batched),
        ("fidelity_scorecard", build_fidelity_scorecard),
        ("vram_and_architecture", build_vram_and_architecture),
    ]
    if args.only:
        want = {s.strip() for s in args.only.split(",") if s.strip()}
        known = {s for s, _ in builders}
        unknown = sorted(want - known)
        if unknown:
            print(f"[charts] unknown --only stem(s): {unknown}", file=sys.stderr)
            return 2
        builders = [(s, fn) for s, fn in builders if s in want]

    total_bytes = 0
    for stem, fn in builders:
        xml_text = fn(data)
        # Validate well-formed XML immediately before writing
        ET.fromstring(xml_text)
        svg_path = os.path.join(out_dir, stem + ".svg")
        with open(svg_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(xml_text)
        sz_svg = os.path.getsize(svg_path)
        total_bytes += sz_svg
        if args.svg_only:
            print(f"[charts] {stem}.svg ({sz_svg} B) (svg-only)")
            continue
        png_path = os.path.join(out_dir, stem + ".png")
        try:
            render_png_required(svg_path, png_path)
        except (RuntimeError, ValueError, OSError) as ex:
            print(f"[charts] FAIL: {ex}", file=sys.stderr)
            return 1
        sz_png = os.path.getsize(png_path)
        total_bytes += sz_png
        print(f"[charts] {stem}.svg ({sz_svg} B) + {stem}.png ({sz_png} B)")
    print(f"[charts] total assets: {total_bytes} B ({total_bytes / 1024.0:.1f} KiB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
