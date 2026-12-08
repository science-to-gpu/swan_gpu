#!/usr/bin/env python3
"""Verify SWAN_GPU public documentation, benchmark data, charts, links, and licensing.

Standard library only (runs cleanly under `python3 -I`). Uses tests.lib.swg_evidence.load_strict
for strict JSON validation so pre_critic.sh passes with zero waivers.
"""
import os
import re
import struct
import subprocess
import sys
import xml.etree.ElementTree as ET

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SITE_DIR = os.path.dirname(SCRIPT_DIR)
REPO_ROOT = os.path.dirname(os.path.dirname(SITE_DIR))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from tests.lib.swg_evidence import is_exact_bool, is_exact_int, is_exact_num, load_strict  # noqa: E402

DATA_PATH = os.path.join(SITE_DIR, "data", "benchmarks.json")
CHARTS_DIR = os.path.join(SITE_DIR, "assets", "charts")
MKDOCS_YML = os.path.join(REPO_ROOT, "mkdocs.yml")
README_DOC = (
    os.path.join(REPO_ROOT, "README_PUBLIC.md")
    if os.path.isfile(os.path.join(REPO_ROOT, "README_PUBLIC.md"))
    else os.path.join(REPO_ROOT, "README.md")
)
LICENSE_PATH = os.path.join(REPO_ROOT, "LICENSE")
NOTICE_PATH = os.path.join(REPO_ROOT, "NOTICE")
LLMS_TXT = os.path.join(SITE_DIR, "llms.txt")
LLMS_FULL = os.path.join(SITE_DIR, "llms-full.txt")

EXPECTED_CHARTS = (
    "speedup_single_run",
    "throughput_batched",
    "fidelity_scorecard",
    "vram_and_architecture",
)
MAX_CHART_ASSETS_BYTES = 2 * 1024 * 1024

LINK_RE = re.compile(r"(!?)\[([^\]]*)\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
EXPLICIT_ID_RE = re.compile(r"\s*\{#([A-Za-z0-9_-]+)\}\s*$")
NAV_MD_RE = re.compile(r":\s+([A-Za-z0-9_./-]+\.md)\s*$")

LEAK_PATTERNS = (
    ("private-home-path", re.compile(r"/home/[a-z][a-z0-9_-]+/")),
    ("lan-ip", re.compile(r"\b192\.168\.[0-9]{1,3}\.[0-9]{1,3}\b")),
    ("mit-license", re.compile(r"\bMIT License\b", re.IGNORECASE)),
)


def slugify_heading(text):
    """Approximate MkDocs / Python-Markdown toc slugify + explicit {#id} support."""
    m = EXPLICIT_ID_RE.search(text)
    if m:
        return m.group(1)
    s = re.sub(r"`([^`]*)`", r"\1", text)
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)
    s = s.lower()
    s = re.sub(r"[^\w\s-]", "", s)
    s = re.sub(r"[\s_]+", "-", s.strip())
    return re.sub(r"-+", "-", s).strip("-")


def collect_anchors(md_path):
    anchors = set()
    in_fence = False
    with open(md_path, "r", encoding="utf-8") as f:
        for ln in f:
            stripped = ln.strip()
            if stripped.startswith("```"):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            m = HEADING_RE.match(ln)
            if m:
                anchors.add(slugify_heading(m.group(2)))
    return anchors


def strip_code_fences(text):
    out = []
    in_fence = False
    for ln in text.splitlines():
        if ln.strip().startswith("```"):
            in_fence = not in_fence
            continue
        if not in_fence:
            out.append(ln)
    return "\n".join(out)


def check_benchmarks(errs):
    data = load_strict(DATA_PATH)
    for k in ("schema", "release_target", "swan_reference", "gpus",
              "single_run", "batched_throughput", "fidelity_scorecard", "vram_profiles", "footnotes"):
        if k not in data:
            errs.append(f"benchmarks.json: missing top-level key '{k}'")
    if errs:
        return
    if data["schema"] != "swg-public-benchmarks/1":
        errs.append(f"benchmarks.json: unexpected schema {data['schema']!r}")
    for row in data["single_run"]:
        if not is_exact_num(row["serial_s"]) or not is_exact_num(row["sm61_s"]) or not is_exact_num(row["sm61_speedup"]):
            errs.append(f"benchmarks.json single_run[{row['id']}]: non-numeric timing/speedup")
            continue
        calc61 = row["serial_s"] / row["sm61_s"]
        if abs(calc61 - row["sm61_speedup"]) > 0.08:
            errs.append(f"benchmarks.json single_run[{row['id']}]: sm61_speedup {row['sm61_speedup']} != {calc61:.2f}")
        if row["sm120_s"] is not None:
            calc120 = row["serial_s"] / row["sm120_s"]
            if not is_exact_num(row["sm120_speedup"]) or abs(calc120 - row["sm120_speedup"]) > 0.15:
                errs.append(f"benchmarks.json single_run[{row['id']}]: sm120_speedup mismatch")
        if not is_exact_bool(row["byte_identical"]) or row["byte_identical"] is not True:
            errs.append(f"benchmarks.json single_run[{row['id']}]: expected byte_identical true")
        if not is_exact_num(row["max_abs_diff_hs_m"]) or row["max_abs_diff_hs_m"] != 0.0:
            errs.append(f"benchmarks.json single_run[{row['id']}]: expected max_abs_diff_hs_m == 0.0")
    for row in data["batched_throughput"]:
        if not is_exact_int(row["cases"]) or row["cases"] < 1:
            errs.append(f"benchmarks.json batched[{row['id']}]: invalid cases")
    for prof in data["vram_profiles"]:
        if not is_exact_num(prof["vram_gb"]) or not is_exact_int(prof["vram_bytes"]):
            errs.append(f"benchmarks.json vram[{prof['id']}]: invalid numbers")


def check_png_no_text_chunks(png_path, errs):
    """Ensure rasterized PNGs carry zero tEXt/zTXt/iTXt metadata chunks."""
    with open(png_path, "rb") as f:
        raw = f.read()
    if raw[:8] != b"\x89PNG\r\n\x1a\n":
        errs.append(f"{os.path.basename(png_path)}: invalid PNG signature")
        return
    pos = 8
    while pos + 12 <= len(raw):
        length = struct.unpack(">I", raw[pos:pos + 4])[0]
        ctype = raw[pos + 4:pos + 8]
        if ctype in (b"tEXt", b"zTXt", b"iTXt"):
            errs.append(f"{os.path.basename(png_path)}: unexpected PNG metadata chunk {ctype.decode('ascii')}")
        pos += 12 + length
        if ctype == b"IEND":
            break


def check_charts(errs):
    gen_script = os.path.join(SCRIPT_DIR, "generate_charts.py")
    res = subprocess.run([sys.executable, "-I", gen_script], capture_output=True, text=True, check=False)
    if res.returncode != 0:
        errs.append(f"generate_charts.py failed (rc={res.returncode}): {res.stderr.strip()}")
        return
    total_bytes = 0
    for stem in EXPECTED_CHARTS:
        svg_path = os.path.join(CHARTS_DIR, stem + ".svg")
        if not os.path.isfile(svg_path):
            errs.append(f"missing chart SVG: {svg_path}")
            continue
        total_bytes += os.path.getsize(svg_path)
        try:
            root = ET.parse(svg_path).getroot()
        except ET.ParseError as e:
            errs.append(f"invalid SVG XML in {stem}.svg: {e}")
            continue
        if not root.tag.endswith("svg"):
            errs.append(f"{stem}.svg root element is not <svg>: {root.tag}")
        if not root.attrib.get("width") or not root.attrib.get("height"):
            errs.append(f"{stem}.svg missing width/height attributes")
        png_path = os.path.join(CHARTS_DIR, stem + ".png")
        if os.path.isfile(png_path):
            total_bytes += os.path.getsize(png_path)
            check_png_no_text_chunks(png_path, errs)
    if total_bytes > MAX_CHART_ASSETS_BYTES:
        errs.append(f"chart assets total {total_bytes} B > limit {MAX_CHART_ASSETS_BYTES} B")


def check_mkdocs_nav(errs):
    if not os.path.isfile(MKDOCS_YML):
        errs.append("missing mkdocs.yml")
        return set()
    nav_files = set()
    in_nav = False
    with open(MKDOCS_YML, "r", encoding="utf-8") as f:
        for ln in f:
            if ln.startswith("nav:"):
                in_nav = True
                continue
            if in_nav:
                if ln and not ln[0].isspace():
                    in_nav = False
                    continue
                m = NAV_MD_RE.search(ln)
                if m:
                    rel = m.group(1)
                    nav_files.add(rel)
                    full = os.path.join(SITE_DIR, rel)
                    if not os.path.isfile(full):
                        errs.append(f"mkdocs.yml nav references missing file: docs/site/{rel}")
    disk_mds = {fn for fn in os.listdir(SITE_DIR) if fn.endswith(".md")}
    unlisted = sorted(disk_mds - nav_files)
    if unlisted:
        errs.append(f"docs/site/*.md not listed in mkdocs.yml nav: {unlisted}")
    return nav_files


def check_links(errs):
    md_files = [README_DOC] + [
        os.path.join(SITE_DIR, fn) for fn in sorted(os.listdir(SITE_DIR)) if fn.endswith(".md")
    ]
    anchor_cache = {}
    for path in md_files:
        if not os.path.isfile(path):
            errs.append(f"missing markdown file: {path}")
            continue
        base_dir = os.path.dirname(path)
        with open(path, "r", encoding="utf-8") as f:
            body = strip_code_fences(f.read())
        for m in LINK_RE.finditer(body):
            target = m.group(3)
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            if target.startswith("#"):
                slug = target[1:]
                if path not in anchor_cache:
                    anchor_cache[path] = collect_anchors(path)
                if slug not in anchor_cache[path]:
                    errs.append(f"{os.path.relpath(path, REPO_ROOT)}: broken self-anchor '{target}'")
                continue
            parts = target.split("#", 1)
            rel_target = parts[0]
            frag = parts[1] if len(parts) == 2 else None
            resolved = os.path.normpath(os.path.join(base_dir, rel_target))
            if not os.path.exists(resolved):
                errs.append(f"{os.path.relpath(path, REPO_ROOT)}: broken relative link '{target}'")
                continue
            if frag and resolved.endswith(".md"):
                if resolved not in anchor_cache:
                    anchor_cache[resolved] = collect_anchors(resolved)
                if frag not in anchor_cache[resolved]:
                    errs.append(f"{os.path.relpath(path, REPO_ROOT)}: broken anchor '#{frag}' in '{rel_target}'")


def check_llms_and_license(nav_files, errs):
    for p, reqs in (
        (LICENSE_PATH, ("GNU GENERAL PUBLIC LICENSE", "Version 3, 29 June 2007")),
        (NOTICE_PATH, ("Delft University of Technology", "GPL-3.0-or-later")),
        (LLMS_TXT, ("https://science-to-gpu.github.io/swan_gpu/", "llms-full.txt")),
        (LLMS_FULL, ("GPL-3.0-or-later", "swg-serve/1", "FullPhysEngine")),
    ):
        if not os.path.isfile(p):
            errs.append(f"missing required file: {os.path.relpath(p, REPO_ROOT)}")
            continue
        txt = open(p, "r", encoding="utf-8").read()
        for r in reqs:
            if r not in txt:
                errs.append(f"{os.path.relpath(p, REPO_ROOT)}: missing expected text {r!r}")

    # Verify every site link in llms.txt resolves to a real page or static asset
    if os.path.isfile(LLMS_TXT):
        prefix = "https://science-to-gpu.github.io/swan_gpu/"
        txt = open(LLMS_TXT, "r", encoding="utf-8").read()
        for m in LINK_RE.finditer(txt):
            url = m.group(3)
            if not url.startswith(prefix):
                continue
            tail = url[len(prefix):]
            if not tail:
                continue
            if tail.endswith("/"):
                md_name = tail.rstrip("/") + ".md"
                if md_name not in nav_files:
                    errs.append(f"llms.txt links to unknown page '{url}' (expected docs/site/{md_name})")
            else:
                asset_path = os.path.join(SITE_DIR, tail)
                if not os.path.isfile(asset_path):
                    errs.append(f"llms.txt links to missing static file '{url}'")


def check_public_doc_hygiene(errs):
    check_files = [README_DOC, MKDOCS_YML, LICENSE_PATH, NOTICE_PATH,
                   os.path.join(REPO_ROOT, ".github", "workflows", "docs.yml")]
    for root, dirs, files in os.walk(SITE_DIR):
        dirs.sort()
        for fn in sorted(files):
            if fn.endswith((".md", ".txt", ".json", ".svg", ".yml")):
                check_files.append(os.path.join(root, fn))
    for p in check_files:
        if not os.path.isfile(p):
            continue
        rel = os.path.relpath(p, REPO_ROOT)
        with open(p, "r", encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                for tag, rx in LEAK_PATTERNS:
                    if rx.search(line):
                        errs.append(f"hygiene[{tag}] {rel}:{lineno}: {line.strip()[:100]}")


def main():
    errs = []
    check_benchmarks(errs)
    check_charts(errs)
    nav_files = check_mkdocs_nav(errs)
    check_links(errs)
    check_llms_and_license(nav_files, errs)
    check_public_doc_hygiene(errs)
    if errs:
        for e in errs:
            print(f"FAIL: {e}", file=sys.stderr)
        print(f"[check_docs] FAIL ({len(errs)} error(s))", file=sys.stderr)
        return 1
    print(f"[check_docs] PASS (benchmarks valid, {len(EXPECTED_CHARTS)} SVGs valid XML, "
          f"{len(nav_files)} nav pages, 0 broken links, GPL-3.0-or-later + TU Delft NOTICE verified, 0 leaks)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
