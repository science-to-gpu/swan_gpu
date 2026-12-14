#!/usr/bin/env python3
"""Verify SWAN_GPU public documentation, benchmark data, charts, links, and licensing.

Standard library only (runs cleanly under `python3 -I`). Uses tests.lib.swg_evidence.load_strict
for strict JSON validation so pre_critic.sh passes with zero waivers.
"""
import sys

sys.dont_write_bytecode = True   # Critique #6: never write __pycache__/*.pyc (incl. inside a sealed public export)

import base64  # noqa: E402
import hashlib  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import struct  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import xml.etree.ElementTree as ET  # noqa: E402
import zlib  # noqa: E402

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_SCRIPT_REPO = os.path.dirname(os.path.dirname(os.path.dirname(SCRIPT_DIR)))
if _SCRIPT_REPO not in sys.path:
    sys.path.insert(0, _SCRIPT_REPO)

from tests.lib.swg_evidence import is_exact_bool, is_exact_int, is_exact_num, load_strict  # noqa: E402


def _bind_root(root):
    """R7: every checked path derives from ONE root (default: this script's repo; `--root DIR` rebinds all of them)"""
    global REPO_ROOT, SITE_DIR, DATA_PATH, COMM_DATA_PATH, CHARTS_DIR, MKDOCS_YML, README_DOC, README_REL
    global CHANGELOG_DOC, LICENSE_PATH, NOTICE_PATH, LLMS_TXT, LLMS_FULL, FEATURES_YAML, FULL_MATRIX
    global CMAKELISTS, SCALING_GUIDE_FILES
    REPO_ROOT = os.path.abspath(root)
    SITE_DIR = os.path.join(REPO_ROOT, "docs", "site")
    DATA_PATH = os.path.join(SITE_DIR, "data", "benchmarks.json")
    COMM_DATA_PATH = os.path.join(SITE_DIR, "data", "community_validation.json")
    CHARTS_DIR = os.path.join(SITE_DIR, "assets", "charts")
    MKDOCS_YML = os.path.join(REPO_ROOT, "mkdocs.yml")
    README_DOC = (
        os.path.join(REPO_ROOT, "README_PUBLIC.md")
        if os.path.isfile(os.path.join(REPO_ROOT, "README_PUBLIC.md"))
        else os.path.join(REPO_ROOT, "README.md")
    )
    README_REL = os.path.relpath(README_DOC, REPO_ROOT)
    CHANGELOG_DOC = os.path.join(REPO_ROOT, "CHANGELOG.md")
    LICENSE_PATH = os.path.join(REPO_ROOT, "LICENSE")
    NOTICE_PATH = os.path.join(REPO_ROOT, "NOTICE")
    LLMS_TXT = os.path.join(SITE_DIR, "llms.txt")
    LLMS_FULL = os.path.join(SITE_DIR, "llms-full.txt")
    FEATURES_YAML = os.path.join(REPO_ROOT, "features.yaml")
    FULL_MATRIX = os.path.join(REPO_ROOT, "docs", "FULL_RELEASE_MATRIX.json")
    CMAKELISTS = os.path.join(REPO_ROOT, "CMakeLists.txt")
    # R8: README_REL-derived tuple is rebound too (Pass-5 #1: a frozen import-time copy skipped an export README.md)
    SCALING_GUIDE_FILES = (README_REL, "docs/site/benchmarks.md", "docs/site/user-manual.md",
                           "docs/site/inverse-and-nesting.md", "docs/site/ai-agent-guide.md", "docs/site/llms.txt",
                           "docs/site/llms-full.txt")


_bind_root(_SCRIPT_REPO)

EXPECTED_CHARTS = (
    "speedup_single_run",
    "throughput_batched",
    "fidelity_scorecard",
    "vram_and_architecture",
)
V2_CHARTS = (
    "hero_vram_batch_scaling",
    "community_2d_wavefields",
    "community_testbank_parity",
    "gpu_generation_scaling",
    "inverse_bathymetry_throughput",
)
MAX_CHART_ASSETS_BYTES = 2 * 1024 * 1024
MAX_ALL_CHART_ASSETS_BYTES = 6 * 1024 * 1024

LINK_RE = re.compile(r"(!?)\[([^\]]*)\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
EXPLICIT_ID_RE = re.compile(r"\s*\{#([A-Za-z0-9_-]+)\}\s*$")
NAV_MD_RE = re.compile(r":\s+([A-Za-z0-9_./-]+\.md)\s*$")

LEAK_PATTERNS = (
    ("private-home-path", re.compile(r"/home/[a-z][a-z0-9_-]+/")),
    # tokens spelled with character classes so the exporter's own leak scan never matches this file
    # no trailing \b on private tokens: "_" is a word character (R2 A3: a word-bounded token missed its _-joined lock file)
    ("private-consumer", re.compile(r"waves[_]mgr|waves[_]rnd|wsol[a]ll|a[l]isios|wneon[r]ev|/mnt[/]data/", re.IGNORECASE)),
    ("private-project", re.compile(r"wrf[_]gpu2|riju[_]shinobi|wz[-]gpu[-]lock", re.IGNORECASE)),
    ("private-host", re.compile(r"battle[s]tation|qa[-]host", re.IGNORECASE)),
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


def github_slug(text):
    """GitHub README heading anchor: lowercase, drop punctuation (keep word chars, spaces, hyphens), then EVERY space
    becomes '-' with no collapsing ('Scaling & Batch' -> 'scaling--batch'); explicit {#id} is NOT honoured by GitHub."""
    s = re.sub(r"`([^`]*)`", r"\1", text.strip())
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)
    s = re.sub(r"[^\w\- ]", "", s.lower())
    return s.replace(" ", "-")


def collect_anchors(md_path, slugger=None):
    """slugger=None: MkDocs rules for docs/site pages, GitHub rules for the README (README_PUBLIC.md / README.md)"""
    if slugger is None:
        slugger = github_slug if os.path.basename(md_path) in ("README.md", "README_PUBLIC.md") else slugify_heading
    anchors = set()
    seen = {}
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
                a = slugger(m.group(2))
                if slugger is github_slug and a in seen:   # GitHub de-duplicates repeated headings as a-1, a-2, ...
                    seen[a] += 1
                    a = f"{a}-{seen[a]}"
                else:
                    seen.setdefault(a, 0)
                anchors.add(a)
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


def check_benchmarks(errs, data=None, validated_archs=None):
    data = load_strict(DATA_PATH) if data is None else data
    if validated_archs is None:
        validated_archs = validated_archs_from_cmake()
    for k in ("schema", "release_target", "swan_reference", "gpus",
              "single_run", "batched_throughput", "fidelity_scorecard", "vram_profiles", "footnotes"):
        if k not in data:
            errs.append(f"benchmarks.json: missing top-level key '{k}'")
    if errs:
        return
    if data["schema"] != "swg-public-benchmarks/1":
        errs.append(f"benchmarks.json: unexpected schema {data['schema']!r}")
    # Card metadata must match exact SWG_VALIDATED_CUDA_ARCHS set (not global 'dev', no extra unsealed archs)
    want_arch_set = {f"sm_{a}" for a in validated_archs}
    gpus = data["gpus"]
    if not isinstance(gpus, dict):
        errs.append("benchmarks.json: 'gpus' must be an object")
    else:
        extra_gpu_cards = sorted(set(gpus.keys()) - want_arch_set)
        if extra_gpu_cards:
            errs.append(f"benchmarks.json gpus: unexpected non-validated arch card(s) {extra_gpu_cards} (want {sorted(want_arch_set)})")
        for arch in validated_archs:
            key = f"sm_{arch}"
            card = gpus.get(key)
            if not isinstance(card, dict):
                errs.append(f"benchmarks.json gpus: missing validated arch card '{key}'")
                continue
            short = str(card.get("short", ""))
            if re.search(r"(?i)\bdev\b", short):
                errs.append(f"benchmarks.json gpus[{key}].short still labels validated card as dev: {short!r}")
            vstat = str(card.get("validation_status", ""))
            if not re.search(r"(?i)\bgpu-validated\b", vstat) or re.match(r"(?i)^\s*dev\b", vstat):
                errs.append(f"benchmarks.json gpus[{key}].validation_status does not state gpu-validated release admission: {vstat!r}")
            if arch == "120" and ("26d7b52" not in vstat or "82e536b" not in vstat):
                errs.append(f"benchmarks.json gpus[{key}].validation_status must distinguish native 26d7b52 hero vs historical 82e536b rows")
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
            if "82e536b" not in str(row.get("evidence", "")):
                errs.append(f"benchmarks.json single_run[{row['id']}]: missing historical 82e536b scope in evidence")
        if not is_exact_bool(row["byte_identical"]) or row["byte_identical"] is not True:
            errs.append(f"benchmarks.json single_run[{row['id']}]: expected byte_identical true")
        if not is_exact_num(row["max_abs_diff_hs_m"]) or row["max_abs_diff_hs_m"] != 0.0:
            errs.append(f"benchmarks.json single_run[{row['id']}]: expected max_abs_diff_hs_m == 0.0")
    for row in data["batched_throughput"]:
        if not is_exact_int(row["cases"]) or row["cases"] < 1:
            errs.append(f"benchmarks.json batched[{row['id']}]: invalid cases")
        if row.get("sm120_wall_s") is not None and "82e536b" not in str(row.get("evidence", "")):
            errs.append(f"benchmarks.json batched[{row['id']}]: missing historical 82e536b scope in evidence")
    for prof in data["vram_profiles"]:
        if not is_exact_num(prof["vram_gb"]) or not is_exact_int(prof["vram_bytes"]):
            errs.append(f"benchmarks.json vram[{prof['id']}]: invalid numbers")
    # Retain historical attributions + match current validated archs in footnotes and scorecard
    sc_by_id = {it.get("id"): it for it in data["fidelity_scorecard"] if isinstance(it, dict)}
    adm = sc_by_id.get("admit_promote")
    if not adm or "22 rows" not in str(adm.get("detail", "")) or "sm_61" not in str(adm.get("detail", "")):
        errs.append("benchmarks.json fidelity_scorecard[admit_promote]: must retain original 22-row sm_61 promotion attribution")
    fn = data["footnotes"]
    if not isinstance(fn, dict):
        errs.append("benchmarks.json: 'footnotes' must be an object")
    else:
        for req_k in ("dissurf", "varfr", "sm120"):
            if not isinstance(fn.get(req_k), str) or not fn[req_k].strip():
                errs.append(f"benchmarks.json footnotes: missing required key '{req_k}'")
        if isinstance(fn.get("varfr"), str):
            varfr_txt = fn["varfr"]
            found_archs = set(re.findall(r"\bsm_\d+\b", varfr_txt))
            if found_archs != want_arch_set:
                errs.append(
                    f"benchmarks.json footnotes.varfr arch set {sorted(found_archs)} != exact "
                    f"SWG_VALIDATED_CUDA_ARCHS {sorted(want_arch_set)}"
                )
            for tok in ("40fe94f", "validation build", "IBOT=3", "IBOT=2", "VARFR=1", "0 bit diffs"):
                if tok not in varfr_txt:
                    errs.append(f"benchmarks.json footnotes.varfr missing historical provenance token {tok!r}")
        if isinstance(fn.get("dissurf"), str):
            for tok in ("40fe94f", "sm_61", "3,138,359", "DISSURF"):
                if tok not in fn["dissurf"]:
                    errs.append(f"benchmarks.json footnotes.dissurf missing historical scope token {tok!r}")
        if isinstance(fn.get("sm120"), str):
            sm120_txt = fn["sm120"]
            for tok in ("82e536b", "26d7b52", "hero_vram", "c1d7728265d7"):
                if tok not in sm120_txt:
                    errs.append(f"benchmarks.json footnotes.sm120 missing scope token {tok!r}")
            cmake_assigns = re.findall(r'SWG_VALIDATED_CUDA_ARCHS\s*=\s*"?([^")]+)"?', sm120_txt)
            if len(cmake_assigns) != 1:
                errs.append(
                    f"benchmarks.json footnotes.sm120 must contain exactly one SWG_VALIDATED_CUDA_ARCHS=... "
                    f"assignment (found {len(cmake_assigns)})"
                )
            else:
                parts = _parse_cmake_arch_list(cmake_assigns[0])
                if parts is None:
                    errs.append(
                        f"benchmarks.json footnotes.sm120 malformed SWG_VALIDATED_CUDA_ARCHS value {cmake_assigns[0]!r}"
                    )
                elif set(parts) != set(validated_archs) or len(parts) != len(validated_archs):
                    errs.append(
                        f"benchmarks.json footnotes.sm120 SWG_VALIDATED_CUDA_ARCHS={parts} "
                        f"!= exact CMakeLists.txt {validated_archs}"
                    )
            extra_sm = set(re.findall(r"\bsm_\d+\b", sm120_txt)) - want_arch_set
            if extra_sm:
                errs.append(
                    f"benchmarks.json footnotes.sm120 mentions unvalidated arch(s) {sorted(extra_sm)} "
                    f"(SWG_VALIDATED_CUDA_ARCHS={sorted(want_arch_set)})"
                )


HERO_STEM = "hero_vram_batch_scaling"
# v2.0.0 option accounting (docs/FULL_RELEASE_MATRIX.json): never conflate gpu-implemented with gpu-validated
ACCOUNTING_RE = re.compile(r"47[^0-9]{1,40}gpu-validated.{0,80}74[^0-9]{1,40}gpu-implemented.{0,80}7[^0-9]{1,40}host-io", re.S)


def card_crc_paragraphs(txt, arch):
    """R5 P3-3: the self-contained '- **<card> (`<arch>`) CRC verification:**' bullet(s) of one card (continuation lines
    until a blank line, the next bullet, a table or a heading), whitespace-flattened"""
    lines, out, i = txt.splitlines(), [], 0
    head = re.compile(r"^- \*\*[^*\n]*\(`" + re.escape(arch) + r"`\) CRC verification:\*\*")
    while i < len(lines):
        if head.match(lines[i]):
            para = [lines[i]]
            i += 1
            while i < len(lines) and lines[i].strip() and not lines[i].lstrip().startswith(("- ", "|", "#")):
                para.append(lines[i])
                i += 1
            out.append(re.sub(r"\s+", " ", " ".join(para)))
        else:
            i += 1
    return out


# R6 P4-3: a non-canonical manual line naming a hero card may not make its own CRC-scope claim
CRC_SCOPE_CLAIM_RE = re.compile(r"(?i)timed repeat|warm-?up|\bCRCs?\b[^\n]*\b(?:captured|checked|computed|taken|recorded)\b"
                                r"|\bCRC[- ]verified\b|\bCRC verification\b")


def check_manual_crc_lines(txt, meas):
    """R6 P4-3: each measured card's EXACT canonical bullet from render_v2_charts.hero_crc_bullets (and the combined line)
    is a whole line of user-manual.md (no substring loophole), and no other line naming a card makes a CRC-scope claim"""
    sys.path.insert(0, SCRIPT_DIR)
    import render_v2_charts as R  # noqa: E402
    errs = []
    try:
        hb = R.hero_crc_bullets({"cards": dict(meas)})
    except (ValueError, KeyError, TypeError) as ex:
        return [f"docs/site/user-manual.md: cannot generate the canonical CRC bullets: {ex}"]
    lines = txt.splitlines()
    for k, want in hb.items():
        n = sum(1 for ln in lines if ln == want)
        if n != 1:
            errs.append(f"docs/site/user-manual.md: canonical {k} CRC line (render_v2_charts.hero_crc_bullets) present {n}x, "
                        f"want exactly 1: {want!r}")
    canon = set(hb.values())
    tags = []
    for a, c in meas:
        tags += [f"`{a}`", R.hero_card_name(c)]
    for i, ln in enumerate(lines, 1):
        if ln in canon or not any(t in ln for t in tags):
            continue
        if CRC_SCOPE_CLAIM_RE.search(ln):
            errs.append(f"docs/site/user-manual.md:{i}: a non-canonical line naming a hero card makes a CRC-scope claim: {ln[:120]!r}")
    return errs


def check_manual_crc_disclosure(txt, meas):
    """R4 P2-3 / R5 P3-3: user-manual.md states, in ONE self-contained bullet per measured card, that card's OWN
    verified / timed counts and repeat count (bound to benchmarks.json) and the final-timed-repeat CRC scope; no
    first-repeat or warmup CRC claim; plus the combined counts"""
    errs = []
    flat = re.sub(r"\s+", " ", txt)
    if re.search(r"first timed repeat", flat, re.I):
        errs.append("docs/site/user-manual.md: a CRC claim names the first timed repeat (CRCs are on the final timed repeat)")
    archs = [a for a, _ in meas]
    tv = tt = 0
    for a, c in meas:
        if not all(k in c for k in ("cases_verified", "cases_timed_solves", "timed_runs_per_batch")):
            errs.append(f"docs/site/user-manual.md: {a} card lacks cases_verified/cases_timed_solves/timed_runs_per_batch")
            continue
        tv += c["cases_verified"]
        tt += c["cases_timed_solves"]
        paras = card_crc_paragraphs(txt, a)
        if len(paras) != 1:
            errs.append(f"docs/site/user-manual.md: expected exactly one '(`{a}`) CRC verification:' bullet, found {len(paras)}")
            continue
        para, runs, tag = paras[0], c["timed_runs_per_batch"], f"docs/site/user-manual.md {a} bullet"
        want = f"`{c['cases_verified']:,d}` CRC-verified copies across `{c['cases_timed_solves']:,d}` timed solves on `{a}`"
        if want not in para:
            errs.append(f"{tag}: missing its own '{want}'")
        if f"`{runs}` timed repeats (`runs={runs}`)" not in para:
            errs.append(f"{tag}: missing its own repeat count '`{runs}` timed repeats (`runs={runs}`)'")
        stated = set(re.findall(r"`(\d+)` timed repeats", para)) | set(re.findall(r"runs=(\d+)", para))
        if stated != {str(runs)}:
            errs.append(f"{tag}: repeat counts {sorted(stated)} != benchmarks.json timed_runs_per_batch {runs}")
        if not re.search(r"\b(?:final|last) timed repeat", para):
            errs.append(f"{tag}: CRC scope (final timed repeat) not stated")
        if re.search(r"first timed repeat|warm-?up", para, re.I):
            errs.append(f"{tag}: claims CRCs on the first timed repeat / warmup")
        for o in archs:
            if o != a and f"`{o}`" in para:
                errs.append(f"{tag}: mentions another card `{o}`")
    if len(meas) > 1:
        want = f"`{tv:,d}` CRC-verified copies across `{tt:,d}` timed solves"
        if f"Combined over both cards: {want}" not in flat:
            errs.append(f"docs/site/user-manual.md: missing combined '{want}'")
    errs.extend(check_manual_crc_lines(txt, meas))
    return errs


def check_hero_and_v2(errs):
    """hero chart data (written only by render_v2_charts.py --ingest-hero), hero assets, v2.0.0 accounting + scaling guide"""
    sys.path.insert(0, SCRIPT_DIR)
    import render_v2_charts as R  # noqa: E402
    data = load_strict(DATA_PATH)
    if data.get("release_target") != "v2.0.0":
        errs.append(f"benchmarks.json: release_target {data.get('release_target')!r} != 'v2.0.0'")
    try:
        R.validate_hero_section(data.get("hero_vram"))
    except (ValueError, KeyError, TypeError) as ex:
        errs.append(f"benchmarks.json hero_vram: {ex}")
        return
    for ext in (".svg", ".png"):
        if not os.path.isfile(os.path.join(CHARTS_DIR, HERO_STEM + ext)):
            errs.append(f"missing hero chart {HERO_STEM}{ext} (run render_v2_charts.py)")
    readme = open(README_DOC, encoding="utf-8").read()
    if f"docs/site/assets/charts/{HERO_STEM}.svg" not in readme.split("## ", 2)[0] + readme.split("## ", 2)[1]:
        errs.append("README: the hero chart must appear in the first section (title chart)")
    mc = load_strict(FULL_MATRIX)["counts"]
    if (mc.get("gpu-validated"), mc.get("gpu-implemented"), mc.get("host-io")) != (47, 74, 7):
        errs.append(f"docs/FULL_RELEASE_MATRIX.json counts {mc} changed: update ACCOUNTING_RE and every public doc")
    for rel in (README_REL, "docs/site/index.md", "docs/site/feature-matrix.md", "docs/site/llms.txt", "docs/site/llms-full.txt"):
        p = os.path.join(REPO_ROOT, rel)
        if os.path.isfile(p) and not ACCOUNTING_RE.search(open(p, encoding="utf-8").read()):
            errs.append(f"{rel}: missing exact v2.0.0 accounting '47 gpu-validated + 74 gpu-implemented + 7 host-io'")
    for rel in SCALING_GUIDE_FILES:
        p = os.path.join(REPO_ROOT, rel)
        if os.path.isfile(p) and not SCALING_RE.search(open(p, encoding="utf-8").read()):
            errs.append(f"{rel}: missing the scaling & batch planning guidance")
    card = data["hero_vram"]["cards"].get("sm_61") or {}
    if card.get("status") == "measured":
        table = R.hero_markdown_table(card)
        pk = f"{card['peak_speedup_vs_serial']:.1f}\u00d7"
        for rel in (README_REL, "docs/site/benchmarks.md", "docs/site/user-manual.md", "docs/site/llms-full.txt"):
            p = os.path.join(REPO_ROOT, rel)
            txt = open(p, encoding="utf-8").read() if os.path.isfile(p) else ""
            if table not in txt:
                errs.append(f"{rel}: the hero table is not the one generated from benchmarks.json (render_v2_charts.hero_markdown_table)")
            if card["receipt_sha256"][:12] not in txt:
                errs.append(f"{rel}: hero receipt sha256 {card['receipt_sha256'][:12]} not cited")
        for rel in (README_REL, "docs/site/benchmarks.md", "docs/site/index.md", "docs/site/llms.txt",
                    "docs/site/ai-agent-guide.md", "docs/site/inverse-and-nesting.md"):
            p = os.path.join(REPO_ROOT, rel)
            txt = open(p, encoding="utf-8").read() if os.path.isfile(p) else ""
            quoted = set(re.findall(r"(\d+\.\d)[\u00d7x]`?\*{0,2} aggregate throughput", txt))
            if quoted != {pk[:-1]}:
                errs.append(f"{rel}: hero peak quoted as {sorted(quoted)} but the measured card says {pk}")
    # R4 P2-3: both counts + the CRC capture scope are published per measured card and stated in the user manual
    meas = [(a, c) for a, c in data["hero_vram"]["cards"].items() if c.get("status") == "measured"]
    for a, c in meas:
        for k in ("cases_verified", "cases_timed_solves", "timed_runs_per_batch", "crc_check_scope"):
            if k not in c:
                errs.append(f"benchmarks.json hero_vram {a}: missing {k}")
        if all(k in c for k in ("cases_verified", "cases_timed_solves", "timed_runs_per_batch", "points")):
            if c["cases_verified"] != sum(p["batch"] for p in c["points"]):
                errs.append(f"benchmarks.json hero_vram {a}: cases_verified != sum of card point batches")
            if c["cases_timed_solves"] != c["timed_runs_per_batch"] * c["cases_verified"]:
                errs.append(f"benchmarks.json hero_vram {a}: cases_timed_solves != timed_runs_per_batch * cases_verified")
            if c.get("crc_check_scope") != R.HERO_CRC_SCOPE:
                errs.append(f"benchmarks.json hero_vram {a}: crc_check_scope != {R.HERO_CRC_SCOPE!r}")
    um = os.path.join(REPO_ROOT, "docs/site/user-manual.md")
    errs.extend(check_manual_crc_disclosure(open(um, encoding="utf-8").read() if os.path.isfile(um) else "", meas))
    for a, c in data["hero_vram"]["cards"].items():
        if c["status"] == "pending" and re.search(r"sm_120[^\n]{0,60}hero[^\n]{0,40}\d+(?:\.\d+)?\u00d7", readme):
            errs.append("README: an sm_120 hero number is quoted while the sm_120 hero card is pending [U]")


# ---------------------------------------------------------------- R2 A4: stale-claim guards (ground truth read from the repo)
SWITCH_ROW = {
    "KSPHER": "grid.spherical", "ONED": "grid.oned", "KREPTX": "grid.repeating_x", "NSTATC": "mode.nstatc",
    "PROPSC": "propagation.scheme", "IREFR": "propagation.irefr", "ITFRE": "propagation.itfre", "DYNDEP": "depth.dyndep",
    "ICOND": "init.icond", "IGEN": "generation.igen", "IWIND": "wind.iwind", "IDRAG": "wind.idrag",
    "IWCAP": "whitecapping.iwcap", "IQUAD": "quadruplets.iquad", "ITRIAD": "triads.itriad", "IBIPH": "triads.ibiph",
    "ISURF": "breaking.isurf", "IFRSRF": "breaking.ifrsrf", "IDISRF": "breaking.idisrf", "IBOT": "friction.ibot",
    "VARFR": "friction.varfr", "IDIFFR": "diffraction.idiffr", "ICUR": "current.icur", "IVEG": "vegetation.iveg",
    "ITURBV": "turbulence.iturbv", "IMUD": "mud.imud", "IICE": "ice.iice", "IBRAG": "bragg.ibrag", "IQCM": "qcm.iqcm",
    "LSETUP": "setup.lsetup", "LSRFB": "surfbeat.lsrfb", "BRESCL": "limiter.brescl", "OPTG": "grid.type",
}
OPTG_VALUE = {"1": "regular", "3": "curvilinear", "5": "unstructured"}
# (tag, regex): wording that only a pre-v2.0.0 document can contain
STALE_CLAIMS = (
    ("v1.x-roadmap", re.compile(r"\bv1\.x\b")),
    ("staged-promotion", re.compile(r"(?i)staged for[^\n]{0,60}promotion|\b22\s*(?:\u2192|->|\\u2192)\s*25\b")),
    ("old-row-counts", re.compile(r"\b22 (?:explicit|validated) rows\b|\b44 census\b|\(3 rows\b")),
    ("old-bibtex-version", re.compile(r"version\s*=\s*\{1\.")),
    ("old-dissurf-pending", re.compile(r"(?i)pending (?:the final )?1-row")),
    # R3 A2: CRCs are captured on the final timed repeat per batch size only: never publish a timed-solve count as CRC-verified
    ("crc-timed-conflation", re.compile(r"\b0\s*/\s*(?:2,721|6,386|9,107)\b|\b(?:2,721|6,386|9,107)`?\s+CRC\b"
                                        r"|CRC mismatches (?:over|across) `?(?:2,721|6,386|9,107)\b")),
)
# R3 A3: once SWG_VALIDATED_CUDA_ARCHS lists 120, no public line may give the default as "61" alone, schedule the sm_120
# promotion after v2.0.0, or use sm_120 as the example of an unsealed architecture
SM120_PROMOTED_CLAIMS = (
    ("default-61-only", re.compile(r'(?i)SWG_VALIDATED_CUDA_ARCHS\s*=?\s*`?"61"|default\s+`?"61"')),
    ("post-v2-sm120-promotion", re.compile(r"(?i)post-`?v2\.0\.0[^\n]*sm_120[^\n]*promot")),
    ("unsealed-range-sm120", re.compile(r"sm_[0-9]+`?\s*(?:\u2013|-|to)\s*`?sm_120\b")),
)
# R3 A4: internal project-record references never ship (ledger IDs, findings file, environment rule IDs). A scientific
# exponent such as 1E35 is not a rule ID (digit / dot before the E).
INTERNAL_REF_PATTERNS = (
    ("ledger-ref", re.compile(r"(?i)\bledger\s+L\d+")),
    ("ledger-id", re.compile(r"\bL0\d{3}\b")),
    ("findings-file", re.compile(r"FINDINGS\.md")),
    ("rule-id", re.compile(r"(?<![0-9.])\bE[1-9][0-9]\b")),
)


SM120_RX = re.compile(r"sm__?120\b")
SM120_PENDING_RX = re.compile(r"(?i)\bpending\b|not yet (?:promoted|validated|sealed)|pre-promotion")


def yaml_rows():
    """(id, value) -> status from features.yaml `rows:` (flow mappings, one per line)"""
    body = open(FEATURES_YAML, encoding="utf-8").read().split("\nrows:", 1)[1]
    out = {}
    for m in re.finditer(r"^\s*-\s*\{([^}]*)\}", body, re.M):
        kv = dict((k.strip(), v.strip().strip('"')) for k, v in (x.split(":", 1) for x in re.split(r",\s*(?![^\[]*\])", m.group(1)) if ":" in x))
        out[(kv["id"], kv["value"])] = kv["status"]
    return out


def _expand_values(spec):
    vals = []
    for part in spec.split(","):
        part = part.strip()
        m = re.fullmatch(r"(\d+)\.\.(\d+)", part)
        if m:
            vals.extend(str(v) for v in range(int(m.group(1)), int(m.group(2)) + 1))
        elif re.fullmatch(r"\d+", part):
            vals.append(part)
        else:
            return None
    return vals


def _row_key(sw, val):
    rid = SWITCH_ROW.get(sw)
    if rid is None:
        return None
    if sw == "OPTG":
        return (rid, OPTG_VALUE.get(val, "?"))
    if sw == "PROPSC":
        return (rid, f"PROPSC={val}")
    return (rid, val)


def stale_scan_files():
    files = [README_DOC]
    if os.path.isfile(CHANGELOG_DOC):
        files.append(CHANGELOG_DOC)
    for fn in sorted(os.listdir(SITE_DIR)):
        if fn.endswith((".md", ".txt")):
            files.append(os.path.join(SITE_DIR, fn))
    files.append(DATA_PATH)
    for fn in ("generate_charts.py", "render_v2_charts.py"):
        files.append(os.path.join(SITE_DIR, "scripts", fn))
    if os.path.isdir(CHARTS_DIR):
        files += [os.path.join(CHARTS_DIR, fn) for fn in sorted(os.listdir(CHARTS_DIR)) if fn.endswith(".svg")]
    return files


SCALING_RE = re.compile(r"(?i)scaling (?:&|and) batch planning")
BULLET_47_RE = re.compile(r"\*\*`?47`? gpu-validated\*\*")   # backticked or not (R3 A4)
VALIDATED_ROW_RE = re.compile(r"^\| \*\*Validated GPU paths\*\* \|")
SUMMARY_ARCH_FILES = ("docs/site/index.md", "docs/site/ai-agent-guide.md", "docs/site/llms-full.txt",
                      "docs/site/feature-matrix.md")


def validated_archs_from_cmake():
    vm = re.findall(r'(?m)^set\(SWG_VALIDATED_CUDA_ARCHS "([0-9;]+)"', open(CMAKELISTS, encoding="utf-8").read())
    return vm[0].split(";") if len(vm) == 1 else []


def check_summary_archs(errs, files=None, validated_archs=None):
    """Critique #6: every '**`47` gpu-validated**' summary bullet must cite ALL SWG_VALIDATED_CUDA_ARCHS (sm_61 AND sm_120)"""
    if files is None:
        files = [os.path.join(REPO_ROOT, rel) for rel in (README_REL,) + SUMMARY_ARCH_FILES]
    if validated_archs is None:
        validated_archs = validated_archs_from_cmake()
    if not validated_archs:
        errs.append("CMakeLists.txt: SWG_VALIDATED_CUDA_ARCHS not found exactly once")
        return
    for p in files:
        rel = os.path.relpath(p, REPO_ROOT)
        if not os.path.isfile(p):
            errs.append(f"summary-archs: missing {rel}")
            continue
        is_readme = os.path.basename(p).startswith("README")
        bullet_hits = row_hits = 0
        with open(p, encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                is_bullet, is_row = bool(BULLET_47_RE.search(line)), bool(VALIDATED_ROW_RE.search(line))
                if not (is_bullet or is_row):
                    continue
                bullet_hits += is_bullet
                row_hits += is_row
                want_set = {f"sm_{a}" for a in validated_archs}
                found_set = set(re.findall(r"\bsm_\d+\b", line))
                if found_set != want_set:
                    errs.append(f"summary-archs {rel}:{lineno}: '47 gpu-validated' summary arch set {sorted(found_set)} "
                                f"!= exact SWG_VALIDATED_CUDA_ARCHS {sorted(want_set)}")
        # separate counters: the README table row can never stand in for a deleted/rephrased bullet (R3 A4)
        if bullet_hits == 0:
            errs.append(f"summary-archs {rel}: no '**47 gpu-validated**' summary bullet found")
        if is_readme and row_hits == 0:
            errs.append(f"summary-archs {rel}: no '| **Validated GPU paths** |' table row found")


def check_stale_claims(errs, files=None, rows=None, matrix_counts=None, validated_archs=None, chart_stems=None):
    """every public statement of status / version / counts must match features.yaml, FULL_RELEASE_MATRIX.json,
    CMakeLists.txt and the rendered chart set (the arguments exist only for the selftest)"""
    rows = rows if rows is not None else yaml_rows()
    if matrix_counts is None:
        matrix_counts = load_strict(FULL_MATRIX)["counts"]
    if validated_archs is None:
        validated_archs = validated_archs_from_cmake()
    if chart_stems is None:
        chart_stems = sorted({fn[:-4] for fn in os.listdir(CHARTS_DIR) if fn.endswith(".svg")}) if os.path.isdir(CHARTS_DIR) else []
    n_val = sum(1 for v in rows.values() if v == "gpu-validated")
    n_imp = sum(1 for v in rows.values() if v == "gpu-implemented")
    n_charts = len(chart_stems)
    n_v2 = 1 + 4   # render_v2_charts.py: hero + 4 community charts (main())
    files = files if files is not None else stale_scan_files()
    for path in files:
        if not os.path.isfile(path):
            continue
        rel = os.path.relpath(path, REPO_ROOT)
        txt = open(path, encoding="utf-8").read()
        for lineno, line in enumerate(txt.splitlines(), 1):
            for tag, rx in STALE_CLAIMS:
                if rx.search(line):
                    errs.append(f"stale[{tag}] {rel}:{lineno}: {line.strip()[:110]}")
            if "v1.0.0" in line and "superseded by" not in line:
                errs.append(f"stale[v1.0.0] {rel}:{lineno}: v1.0.0 is historical and superseded by v2.0.0")
            for m in re.finditer(r"(?i)\ball (\d+|four|eight|nine)\b[^\n]{0,30}?\b(?:charts|svg)", line):
                n = {"four": 4, "eight": 8, "nine": 9}.get(m.group(1).lower(), None) or int(m.group(1))
                if n != n_charts:
                    errs.append(f"stale[chart-count] {rel}:{lineno}: 'all {m.group(1)}' charts, the site has {n_charts}")
            for m in re.finditer(r"\b(\d+) render_v2_charts\.py charts", line):
                if int(m.group(1)) != n_v2:
                    errs.append(f"stale[chart-count] {rel}:{lineno}: render_v2_charts.py renders {n_v2} charts")
            if "img.shields.io" in line and "sm__120" in line and "120" not in validated_archs and "pending" not in line:
                errs.append(f"stale[badge] {rel}:{lineno}: sm_120 badge without 'pending' (SWG_VALIDATED_CUDA_ARCHS={validated_archs})")
            # reverse guard (Review #5 release-day footgun): once SWG_VALIDATED_CUDA_ARCHS lists 120, no public line may still
            # call sm_120 (badge sm__120 or prose sm_120) pending / unpromoted (published text + rendered SVGs; the chart
            # scripts' own selftest fixtures legitimately hold a "pending" card, their titles are caught in the SVGs)
            if "120" in validated_archs and not path.endswith(".py"):
                for tag, rx in SM120_PROMOTED_CLAIMS:
                    if rx.search(line):
                        errs.append(f"stale[{tag}] {rel}:{lineno}: sm_120 is validated (SWG_VALIDATED_CUDA_ARCHS={validated_archs}): "
                                    f"{line.strip()[:90]}")
            if "120" in validated_archs and not path.endswith(".py") and SM120_RX.search(line) and SM120_PENDING_RX.search(line):
                errs.append(f"stale[sm120-pending] {rel}:{lineno}: sm_120 is validated (SWG_VALIDATED_CUDA_ARCHS={validated_archs}) "
                            f"but the line still calls it pending: {line.strip()[:90]}")
        # feature tables: the status column must equal features.yaml for every switch=value named in the row
        if path.endswith("feature-matrix.md"):
            want = f"`{n_val + n_imp}` rows = `{n_val}` gpu-validated + `{n_imp}` gpu-implemented"
            if want not in txt:
                errs.append(f"stale[row-accounting] {rel}: missing '{want}' (features.yaml)")
            for lineno, line in enumerate(txt.splitlines(), 1):
                if not line.startswith("|"):
                    continue
                cells = [c.strip() for c in line.strip().strip("|").split("|")]
                idx = [i for i, c in enumerate(cells) if re.fullmatch(r"\*\*`(?:gpu-validated|gpu-implemented)`\*\*", c)]
                if len(idx) != 1 or idx[0] not in (2, 3):
                    continue
                status = cells[idx[0]].strip("*`")
                # section 2 tables: | option (`SW=V`) | value | status | notes |; section 3: | group | switches | evidence | status |
                scope = cells[0] if idx[0] == 2 else cells[1]
                for sw, spec in re.findall(r"`([A-Z]+)=([0-9.,]+)`", scope):
                    if sw == "NSTATC" and status == "gpu-implemented":
                        continue   # "NSTATC=1 + sources": the nonstationary mode row itself is validated (transport)
                    for val in (_expand_values(spec) or []):
                        key = _row_key(sw, val)
                        if key is not None and rows.get(key) != status:
                            errs.append(f"stale[status] {rel}:{lineno}: {sw}={val} is {rows.get(key)!r} in features.yaml, doc says {status}")
        # llms-full.txt: the explicit gpu-validated list must be exactly the features.yaml gpu-validated rows
        if path.endswith("llms-full.txt"):
            m = re.search(r"- \*\*`gpu-validated` \((\d+) explicit[^\n]*\n([^\n]*)", txt)
            if not m:
                errs.append(f"stale[llms-validated] {rel}: no '- **`gpu-validated` (N explicit ...' list")
            else:
                listed = set()
                for rid, vals in re.findall(r"`([a-z_]+\.[a-z_]+)=([^`]+)`", m.group(2)):
                    for v in vals.split("|"):
                        v = v.strip()
                        if rid == "propagation.scheme" and not v.startswith("PROPSC="):
                            v = "PROPSC=" + v
                        listed.add((rid, v))
                truth = {k for k, v in rows.items() if v == "gpu-validated"}
                if int(m.group(1)) != n_val or listed != truth:
                    errs.append(f"stale[llms-validated] {rel}: count {m.group(1)} (yaml {n_val}); "
                                f"extra {sorted(listed - truth)}, missing {sorted(truth - listed)}")
            m2 = re.search(r"- \*\*`gpu-implemented` \((\d+) rows", txt)
            if not (m2 and int(m2.group(1)) == n_imp):
                errs.append(f"stale[llms-implemented] {rel}: gpu-implemented row count != {n_imp}")
    if (matrix_counts.get("gpu-implemented") != n_imp):
        errs.append(f"FULL_RELEASE_MATRIX gpu-implemented {matrix_counts.get('gpu-implemented')} != features.yaml {n_imp}")


ADMIT_TEACHING_FILES = (
    "docs/site/user-manual.md",
    "docs/site/ai-agent-guide.md",
    "docs/site/llms-full.txt",
)
ADMIT_TEACH_RE = re.compile(
    r"(?i)(?:^\|\s*`?SWG_ADMIT`?\s*\||^-\s*`?SWG_ADMIT=implemented`?|\badmit\s+`?gpu-implemented`?\s+rows\b)"
)
ADMIT_EXAMPLE_LIST_RE = re.compile(r"(?i)\badmit\s+gpu-implemented\s+rows\s*\(([^)]*)\)")
ADMIT_UNBALANCED_PAREN_RE = re.compile(r"(?i)\badmit\s+gpu-implemented\s+rows\s*\([^)]*$")
ADMIT_UNSEALED_CLAUSE_RE = re.compile(r"(?i)^unsealed\s+(?:CUDA\s+)?archs?(?:\s+builds?)?$")
ADMIT_ITEM_SW_RE = re.compile(r"(?i)^([A-Z][A-Z0-9_]{1,15})\s*=\s*(.+)$")
ADMIT_ITEM_ROWID_RE = re.compile(r"(?i)^([a-z][a-z0-9_]*\.[a-z][a-z0-9_]*)\s*=\s*(.+)$")
ADMIT_OUTSIDE_ASSIGN_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9_.])([A-Za-z][A-Za-z0-9_]*(?:\.[A-Za-z][A-Za-z0-9_]*)?)\s*=\s*"
    r"([^\s,;)|]+(?:\s*(?:[/|]|\.\.)\s*[^\s,;)|]+)*)"
)
ADMIT_BARE_VARFR_RE = re.compile(r"(?i)\bVARFR\b(?!\s*=)")
CMAKE_ARCH_ASSIGN_RE = re.compile(
    r'SWG_VALIDATED_CUDA_ARCHS`?\s*=\s*`?"?([0-9A-Za-z_<>]+(?:\s*[;,]\s*[0-9A-Za-z_<>]+)*)"?`?'
)
GPU_VAL_STRICT_RE = re.compile(r"(?i)`?gpu-validated`?\s*\(\s*`?strict`?\s*,\s*([^)]+)\)")
UNQUALIFIED_RTX_RE = re.compile(
    r"(?i)RTX 5090 \(`?sm_120`?\)\s+(?:measurements|numbers|results|timings)\s+come from development"
)
RENDER_V2_STALE_HEADER_RE = re.compile(r"(?i)sm_120\s+stays\s+\[U\]|sm_120[^\n]{0,40}pending until")
DATA_PNG_RE = re.compile(r"data:image/png;base64,([A-Za-z0-9+/=]+)")


def _parse_cmake_arch_list(raw_val):
    """Parse an assigned SWG_VALIDATED_CUDA_ARCHS value list (e.g. '61;120') into numeric arch strings, or None."""
    s = raw_val.strip().strip('"').strip("'").strip()
    if not s or re.search(r"(?:^[;,]|[;,]$|[;,]\s*[;,])", s):
        return None
    parts = [p for p in re.split(r"[;,\s]+", s) if p]
    if not parts or any(not re.fullmatch(r"\d+", p) for p in parts):
        return None
    return parts


def _expand_admit_values(spec):
    """Expand switch value specs such as '2', '2/3', '2 | 5', '2 / 3', or '1 .. 4'. Reject empty or malformed parts."""
    if not spec or not spec.strip():
        return None
    vals = []
    for raw in re.split(r"[/|]", spec):
        part = raw.strip()
        if not part:
            return None
        m = re.fullmatch(r"(\d+)\s*\.\.\s*(\d+)", part)
        if m:
            lo, hi = int(m.group(1)), int(m.group(2))
            if hi < lo or (hi - lo) > 32:
                return None
            vals.extend(str(v) for v in range(lo, hi + 1))
        elif re.fullmatch(r"\d+", part):
            vals.append(part)
        else:
            return None
    return vals


def _expand_admit_row_values(vspec):
    """Expand feature-row value specs such as '2', '2 | 5', '2/3'. Reject empty parts or unparsed suffixes."""
    if not vspec or not vspec.strip():
        return None
    vals = []
    for raw in re.split(r"[/|]", vspec):
        part = raw.strip()
        if not part or not re.fullmatch(r"[A-Za-z0-9_>=.-]+", part):
            return None
        vals.append(part)
    return vals


def _validate_admit_item(item, rel, lineno, rows, errs):
    """Validate one complete SWG_ADMIT=implemented example item (case-insensitive switch, fail-closed on unknown/suffix)."""
    if re.fullmatch(r"(?i)VARFR", item):
        key = _row_key("VARFR", "1")
        st = rows.get(key)
        if st != "gpu-implemented":
            errs.append(
                f"admit-example {rel}:{lineno}: VARFR=1 ({key[0]}={key[1]}) is {st!r} "
                f"in features.yaml, must be 'gpu-implemented' for SWG_ADMIT=implemented"
            )
        return 1
    m_rid = ADMIT_ITEM_ROWID_RE.fullmatch(item)
    if m_rid:
        rid = m_rid.group(1).lower()
        vals = _expand_admit_row_values(m_rid.group(2).strip())
        if not vals:
            errs.append(f"admit-example {rel}:{lineno}: malformed feature-row value/suffix in {item!r}")
            return 0
        cnt = 0
        for v in vals:
            v_norm = ("PROPSC=" + v) if (rid == "propagation.scheme" and not v.startswith("PROPSC=")) else v
            if (rid, v_norm) not in rows:
                errs.append(
                    f"admit-example {rel}:{lineno}: unknown feature row/value {rid}={v_norm} "
                    f"in features.yaml (from {item!r})"
                )
                continue
            cnt += 1
            st = rows[(rid, v_norm)]
            if st != "gpu-implemented":
                errs.append(
                    f"admit-example {rel}:{lineno}: {rid}={v_norm} is {st!r} "
                    f"in features.yaml, must be 'gpu-implemented' for SWG_ADMIT=implemented"
                )
        return cnt
    m_sw = ADMIT_ITEM_SW_RE.fullmatch(item)
    if m_sw:
        sw = m_sw.group(1).upper()
        if sw not in SWITCH_ROW:
            errs.append(
                f"admit-example {rel}:{lineno}: unknown switch {sw!r} in SWG_ADMIT=implemented example {item!r}"
            )
            return 0
        vals = _expand_admit_values(m_sw.group(2).strip())
        if not vals:
            errs.append(
                f"admit-example {rel}:{lineno}: malformed switch value/suffix in SWG_ADMIT=implemented example {item!r}"
            )
            return 0
        cnt = 0
        for val in vals:
            key = _row_key(sw, val)
            if key is None or key not in rows:
                errs.append(
                    f"admit-example {rel}:{lineno}: unknown switch/value {sw}={val} "
                    f"in features.yaml (from {item!r})"
                )
                continue
            cnt += 1
            st = rows[key]
            if st != "gpu-implemented":
                errs.append(
                    f"admit-example {rel}:{lineno}: {sw}={val} ({key[0]}={key[1]}) is {st!r} "
                    f"in features.yaml, must be 'gpu-implemented' for SWG_ADMIT=implemented"
                )
        return cnt
    errs.append(f"admit-example {rel}:{lineno}: unrecognized/unparsed SWG_ADMIT=implemented example item {item!r}")
    return 0


def check_admit_examples(errs, files=None, rows=None, require_all_files=False):
    """Critique #8 §2: SWG_ADMIT=implemented teaching examples must match gpu-implemented rows in features.yaml."""
    rows = rows if rows is not None else yaml_rows()
    if files is None:
        required_paths = {os.path.join(REPO_ROOT, rel) for rel in ADMIT_TEACHING_FILES}
        scan = list(required_paths)
        for p in stale_scan_files():
            if p.endswith((".md", ".txt")) and p not in required_paths:
                scan.append(p)
        files = sorted(scan)
    else:
        required_paths = set(files) if require_all_files else set()
    for p in files:
        rel = os.path.relpath(p, REPO_ROOT) if p.startswith(REPO_ROOT) else os.path.basename(p)
        if not os.path.isfile(p):
            if p in required_paths:
                errs.append(f"admit-example: missing required teaching file {rel}")
            continue
        teach_lines = 0
        examples_found = 0
        with open(p, encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                if not ADMIT_TEACH_RE.search(line):
                    continue
                teach_lines += 1
                # Strip markdown backticks and consume every complete example item fail-closed
                norm = line.replace("`", "")
                if ADMIT_UNBALANCED_PAREN_RE.search(norm):
                    errs.append(f"admit-example {rel}:{lineno}: unbalanced parenthesis in SWG_ADMIT=implemented example list")
                m_list = ADMIT_EXAMPLE_LIST_RE.search(norm)
                if m_list:
                    inner = m_list.group(1).replace(r"\|", "|").strip()
                    inner = re.sub(r"(?i)^(?:e\.g\.?,?|for\s+example:?|such\s+as)\s+", "", inner).strip()
                    if not inner:
                        errs.append(f"admit-example {rel}:{lineno}: empty SWG_ADMIT=implemented example list")
                    else:
                        for raw_chunk in inner.split(","):
                            item = re.sub(r"(?i)^(?:or|and)\s+", "", raw_chunk.strip()).strip()
                            if not item:
                                errs.append(f"admit-example {rel}:{lineno}: empty item in SWG_ADMIT=implemented example list")
                                continue
                            if ADMIT_UNSEALED_CLAUSE_RE.fullmatch(item):
                                continue
                            examples_found += _validate_admit_item(item, rel, lineno, rows, errs)
                    rest = norm[:m_list.start()] + norm[m_list.end():]
                else:
                    rest = norm
                rest_clean = re.sub(r"(?i)\bSWG_ADMIT\s*=\s*implemented\b", "", rest)
                if rest_clean.lstrip().startswith("|"):
                    rest_segments = [seg.replace("\x00", "|") for seg in rest_clean.replace(r"\|", "\x00").split("|")]
                else:
                    rest_segments = [rest_clean.replace(r"\|", "|")]
                for seg in rest_segments:
                    if ADMIT_BARE_VARFR_RE.search(seg):
                        examples_found += _validate_admit_item("VARFR", rel, lineno, rows, errs)
                    for m_out in ADMIT_OUTSIDE_ASSIGN_RE.finditer(seg):
                        cand = f"{m_out.group(1)}={m_out.group(2)}"
                        examples_found += _validate_admit_item(cand, rel, lineno, rows, errs)
        if p in required_paths:
            if teach_lines == 0:
                errs.append(f"admit-example {rel}: missing SWG_ADMIT=implemented teaching line")
            elif examples_found == 0:
                errs.append(f"admit-example {rel}: SWG_ADMIT=implemented teaching line cites no concrete gpu-implemented switch examples")


def check_release_arch_and_scope(errs, files=None, validated_archs=None, readme_path=None, render_v2_path=None):
    """Critique #8 §2: current release arch claims match exact CMakeLists.txt set, README RTX scope qualified, render_v2 header fresh."""
    if validated_archs is None:
        validated_archs = validated_archs_from_cmake()
    if not validated_archs:
        errs.append("release-arch: SWG_VALIDATED_CUDA_ARCHS not found in CMakeLists.txt")
        return
    want_arch_set = {f"sm_{a}" for a in validated_archs}
    if files is None:
        files = [p for p in stale_scan_files() if not p.endswith(".py")]
    for p in files:
        if not os.path.isfile(p):
            continue
        rel = os.path.relpath(p, REPO_ROOT) if p.startswith(REPO_ROOT) else os.path.basename(p)
        with open(p, encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                if UNQUALIFIED_RTX_RE.search(line):
                    errs.append(f"rtx-scope {rel}:{lineno}: unqualified RTX 5090 development measurement claim")
                if re.search(r"(?i)first sm_61 promotion|v1\.0\.0", line):
                    continue
                for m in GPU_VAL_STRICT_RE.finditer(line):
                    scope = m.group(1)
                    found_archs = set(re.findall(r"\bsm_\d+\b", scope))
                    if not found_archs:
                        continue
                    if found_archs != want_arch_set:
                        errs.append(
                            f"release-arch {rel}:{lineno}: 'gpu-validated (strict, {scope})' arch set {sorted(found_archs)} "
                            f"!= exact SWG_VALIDATED_CUDA_ARCHS {sorted(want_arch_set)}"
                        )
                for m_cm in CMAKE_ARCH_ASSIGN_RE.finditer(line):
                    raw_cm = m_cm.group(1)
                    if "<" in raw_cm:
                        continue  # placeholder example such as 61;120;<your_sm>
                    parts = _parse_cmake_arch_list(raw_cm)
                    if parts is None:
                        errs.append(f"release-arch {rel}:{lineno}: malformed SWG_VALIDATED_CUDA_ARCHS={raw_cm!r}")
                    elif set(parts) != set(validated_archs) or len(parts) != len(validated_archs):
                        errs.append(
                            f"release-arch {rel}:{lineno}: SWG_VALIDATED_CUDA_ARCHS={parts} "
                            f"!= exact CMakeLists.txt {validated_archs}"
                        )
    rp = README_DOC if readme_path is None else readme_path
    if rp and os.path.isfile(rp):
        rrel = os.path.relpath(rp, REPO_ROOT) if rp.startswith(REPO_ROOT) else os.path.basename(rp)
        rtxt = open(rp, encoding="utf-8").read()
        for lineno, line in enumerate(rtxt.splitlines(), 1):
            if UNQUALIFIED_RTX_RE.search(line):
                errs.append(f"rtx-scope {rrel}:{lineno}: unqualified RTX 5090 development measurement claim")
        for tok in ("40fe94f", "82e536b", "26d7b52"):
            if tok not in rtxt:
                errs.append(f"rtx-scope {rrel}: missing historical/native measurement scope token {tok!r}")
    rv2 = os.path.join(SITE_DIR, "scripts", "render_v2_charts.py") if render_v2_path is None else render_v2_path
    if rv2 and "120" in validated_archs and os.path.isfile(rv2):
        rrel = os.path.relpath(rv2, REPO_ROOT) if rv2.startswith(REPO_ROOT) else os.path.basename(rv2)
        head = "\n".join(open(rv2, encoding="utf-8").read().splitlines()[:20])
        if RENDER_V2_STALE_HEADER_RE.search(head):
            errs.append(f"release-arch {rrel}: header still describes sm_120 as pending/unmeasured")


def _decode_embedded_png_scanlines(raw):
    """Return canonical (IHDR payload + uncompressed IDAT scanlines) digest for an embedded PNG."""
    if len(raw) < 33 or raw[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("embedded PNG has invalid signature")
    pos = 8
    ihdr = None
    idat = bytearray()
    seen_iend = False
    while pos + 12 <= len(raw):
        length = struct.unpack(">I", raw[pos:pos + 4])[0]
        ctype = raw[pos + 4:pos + 8]
        end = pos + 8 + length
        if end + 4 > len(raw):
            raise ValueError(f"embedded PNG truncated chunk {ctype!r}")
        payload = raw[pos + 8:end]
        crc_want = struct.unpack(">I", raw[end:end + 4])[0]
        if (zlib.crc32(ctype + payload) & 0xFFFFFFFF) != crc_want:
            raise ValueError(f"embedded PNG CRC mismatch in {ctype!r}")
        if ctype in (b"tEXt", b"zTXt", b"iTXt"):
            raise ValueError(f"embedded PNG unexpected metadata chunk {ctype.decode('ascii')}")
        if ctype == b"IHDR":
            if ihdr is not None or length != 13:
                raise ValueError("embedded PNG invalid/duplicate IHDR")
            ihdr = payload
        elif ctype == b"IDAT":
            idat.extend(payload)
        elif ctype == b"IEND":
            if length != 0 or end + 4 != len(raw):
                raise ValueError("embedded PNG invalid IEND")
            seen_iend = True
            break
        pos = end + 4
    if ihdr is None or not idat or not seen_iend:
        raise ValueError("embedded PNG incomplete structure")
    raw_scanlines = zlib.decompress(bytes(idat))
    return hashlib.sha256(ihdr + raw_scanlines).hexdigest()


def _canonical_svg_digest(svg_path):
    """Canonical digest of an SVG: exact XML text outside embedded PNG data URIs + exact decoded PNG scanlines."""
    txt = open(svg_path, "r", encoding="utf-8").read()
    img_digests = []

    def _repl(m):
        raw = base64.b64decode(m.group(1).encode("ascii"))
        img_digests.append(_decode_embedded_png_scanlines(raw))
        return "data:image/png;base64,<IMG>"

    skeleton = DATA_PNG_RE.sub(_repl, txt)
    return hashlib.sha256(skeleton.encode("utf-8")).hexdigest(), tuple(img_digests)


def _png_rgba_digest(png_path):
    """Exact (width, height, sha256(8-bit RGBA pixels)) via ImageMagick; fails closed if magick is missing/errors."""
    magick = shutil.which("magick")
    if not magick:
        raise RuntimeError("ImageMagick 'magick' not found in PATH")
    with open(png_path, "rb") as f:
        hdr = f.read(24)
    if len(hdr) < 24 or hdr[:8] != b"\x89PNG\r\n\x1a\n" or hdr[12:16] != b"IHDR":
        raise ValueError(f"{os.path.basename(png_path)}: invalid PNG/IHDR header")
    w, h = struct.unpack(">II", hdr[16:24])
    res = subprocess.run([magick, png_path, "-alpha", "on", "-depth", "8", "rgba:-"], capture_output=True, check=False)
    if res.returncode != 0 or len(res.stdout) != w * h * 4:
        raise ValueError(f"{os.path.basename(png_path)}: magick RGBA decode failed (rc={res.returncode}, len={len(res.stdout)} != {w * h * 4})")
    return w, h, hashlib.sha256(res.stdout).hexdigest()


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


def _compare_chart_pair(stem, committed_dir, fresh_dir, verify_png_fn, errs, ci_svg_only=False):
    """Verify one committed SVG + PNG pair against a freshly rendered pair in scratch (read-only).

    Default (ci_svg_only=False): full strict SVG parity + PNG integrity + exact magick RGBA pixel parity.
    CI mode (ci_svg_only=True): full SVG parity + PNG existence, IHDR non-zero dims, CRC/zlib/IEND integrity,
    and zero metadata text chunks (skips only the OS-font-dependent magick RGBA raster comparison).
    """
    svg_comm = os.path.join(committed_dir, stem + ".svg")
    svg_fresh = os.path.join(fresh_dir, stem + ".svg")
    png_comm = os.path.join(committed_dir, stem + ".png")
    png_fresh = os.path.join(fresh_dir, stem + ".png")
    asset_bytes = 0

    if not os.path.isfile(svg_comm):
        errs.append(f"charts: missing committed SVG {stem}.svg")
    elif not os.path.isfile(svg_fresh):
        errs.append(f"charts: generator did not emit fresh SVG {stem}.svg")
    else:
        asset_bytes += os.path.getsize(svg_comm)
        try:
            root = ET.parse(svg_comm).getroot()
            if not root.tag.endswith("svg"):
                errs.append(f"{stem}.svg root element is not <svg>: {root.tag}")
            if not root.attrib.get("width") or not root.attrib.get("height"):
                errs.append(f"{stem}.svg missing width/height attributes")
            if _canonical_svg_digest(svg_comm) != _canonical_svg_digest(svg_fresh):
                errs.append(f"charts: committed {stem}.svg differs from fresh scratch render (re-render charts)")
        except (ET.ParseError, ValueError, OSError, zlib.error) as ex:
            errs.append(f"charts: invalid SVG {stem}.svg: {ex}")

    if not os.path.isfile(png_comm):
        errs.append(f"charts: missing required committed PNG {stem}.png")
    elif not ci_svg_only and not os.path.isfile(png_fresh):
        errs.append(f"charts: generator did not emit fresh PNG {stem}.png")
    else:
        asset_bytes += os.path.getsize(png_comm)
        try:
            verify_png_fn(png_comm)
            check_png_no_text_chunks(png_comm, errs)
            if not ci_svg_only:
                d_comm = _png_rgba_digest(png_comm)
                d_fresh = _png_rgba_digest(png_fresh)
                if d_comm != d_fresh:
                    errs.append(
                        f"charts: committed {stem}.png differs from fresh scratch render "
                        f"(dims {d_comm[:2]} vs {d_fresh[:2]}, rgba {d_comm[2][:12]} vs {d_fresh[2][:12]})"
                    )
        except (ValueError, RuntimeError, OSError) as ex:
            errs.append(f"charts: invalid/unverifiable PNG {stem}.png: {ex}")
    return asset_bytes


def check_charts(errs, ci_svg_only=False):
    """Critique #8 §2: render ALL 9 charts into scratch (never mutating repo/export) and fail closed on any SVG/PNG drift."""
    if not ci_svg_only and not shutil.which("magick"):
        errs.append("charts: ImageMagick 'magick' not found in PATH (fail-closed: PNG parity requires magick)")
        return
    sys.path.insert(0, SCRIPT_DIR)
    import render_v2_charts as R  # noqa: E402

    gen_script = os.path.join(SITE_DIR, "scripts", "generate_charts.py")
    v2_script = os.path.join(SITE_DIR, "scripts", "render_v2_charts.py")
    svg_flag = ["--svg-only"] if ci_svg_only else []
    with tempfile.TemporaryDirectory(prefix="swg_check_charts_") as td:
        td_leg = os.path.join(td, "legacy")
        td_v2 = os.path.join(td, "v2")
        os.makedirs(td_leg, exist_ok=True)
        os.makedirs(td_v2, exist_ok=True)
        res_leg = subprocess.run(
            [sys.executable, "-I", "-B", gen_script, "--data", DATA_PATH, "--out-dir", td_leg] + svg_flag,
            capture_output=True, text=True, check=False, timeout=180,
        )
        if res_leg.returncode != 0:
            errs.append(f"generate_charts.py failed (rc={res_leg.returncode}): {(res_leg.stderr or res_leg.stdout).strip()}")
            return
        res_v2 = subprocess.run(
            [sys.executable, "-I", "-B", v2_script, "--bench-data", DATA_PATH, "--data", COMM_DATA_PATH, "--out-dir", td_v2] + svg_flag,
            capture_output=True, text=True, check=False, timeout=180,
        )
        if res_v2.returncode != 0:
            errs.append(f"render_v2_charts.py failed (rc={res_v2.returncode}): {(res_v2.stderr or res_v2.stdout).strip()}")
            return
        legacy_bytes = 0
        for stem in EXPECTED_CHARTS:
            legacy_bytes += _compare_chart_pair(stem, CHARTS_DIR, td_leg, R.verify_png_integrity, errs, ci_svg_only=ci_svg_only)
        v2_bytes = 0
        for stem in V2_CHARTS:
            v2_bytes += _compare_chart_pair(stem, CHARTS_DIR, td_v2, R.verify_png_integrity, errs, ci_svg_only=ci_svg_only)
        if legacy_bytes > MAX_CHART_ASSETS_BYTES:
            errs.append(f"legacy chart assets total {legacy_bytes} B > limit {MAX_CHART_ASSETS_BYTES} B")
        if legacy_bytes + v2_bytes > MAX_ALL_CHART_ASSETS_BYTES:
            errs.append(f"all chart assets total {legacy_bytes + v2_bytes} B > limit {MAX_ALL_CHART_ASSETS_BYTES} B")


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
    md_files = [README_DOC]
    if os.path.isfile(CHANGELOG_DOC):
        md_files.append(CHANGELOG_DOC)
    md_files += [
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

    # Verify every site link in llms.txt resolves to a real page (and optional #anchor) or static asset
    if os.path.isfile(LLMS_TXT):
        prefix = "https://science-to-gpu.github.io/swan_gpu/"
        txt = open(LLMS_TXT, "r", encoding="utf-8").read()
        anchor_cache = {}
        for m in LINK_RE.finditer(txt):
            url = m.group(3)
            if not url.startswith(prefix):
                continue
            tail = url[len(prefix):]
            if not tail:
                continue
            parts = tail.split("#", 1)
            page_part = parts[0]
            frag = parts[1] if len(parts) == 2 else None
            if page_part.endswith("/"):
                md_name = page_part.rstrip("/") + ".md"
                if md_name not in nav_files:
                    errs.append(f"llms.txt links to unknown page '{url}' (expected docs/site/{md_name})")
                elif frag:
                    md_path = os.path.join(SITE_DIR, md_name)
                    if md_path not in anchor_cache:
                        anchor_cache[md_path] = collect_anchors(md_path)
                    if frag not in anchor_cache[md_path]:
                        errs.append(f"llms.txt links to unknown anchor '#{frag}' on '{url}'")
            else:
                asset_path = os.path.join(SITE_DIR, page_part)
                if not os.path.isfile(asset_path):
                    errs.append(f"llms.txt links to missing static file '{url}'")


def check_public_doc_hygiene(errs):
    check_files = [README_DOC, MKDOCS_YML, LICENSE_PATH, NOTICE_PATH,
                   os.path.join(REPO_ROOT, ".github", "workflows", "docs.yml")]
    if os.path.isfile(CHANGELOG_DOC):
        check_files.append(CHANGELOG_DOC)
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


def check_internal_refs(errs, files=None):
    """R3 A4: README + CHANGELOG + every published docs/site text file (incl. shipped scripts & SVGs) is internal-ref free"""
    if files is None:
        files = [README_DOC]
        if os.path.isfile(CHANGELOG_DOC):
            files.append(CHANGELOG_DOC)
        for root, dirs, fns in os.walk(SITE_DIR):
            dirs.sort()
            files += [os.path.join(root, fn) for fn in sorted(fns) if fn.endswith((".md", ".txt", ".json", ".svg", ".yml", ".py", ".html"))]
    for p in files:
        if not os.path.isfile(p):
            continue
        rel = os.path.relpath(p, REPO_ROOT)
        with open(p, encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                for tag, rx in INTERNAL_REF_PATTERNS:
                    if rx.search(line):
                        errs.append(f"internal[{tag}] {rel}:{lineno}: {line.strip()[:100]}")


def selftest():
    """negative probes of the R2 A4 stale-claim guards on synthetic documents (ground truth injected)"""
    import tempfile
    rows = {("friction.ibot", "2"): "gpu-validated", ("friction.ibot", "4"): "gpu-implemented",
            ("propagation.scheme", "PROPSC=1"): "gpu-validated", ("grid.type", "curvilinear"): "gpu-implemented"}
    mc = {"gpu-implemented": 2}
    stems = ["c%d" % i for i in range(9)]
    good_fm = ("`4` rows = `2` gpu-validated + `2` gpu-implemented\n"
               "| `FRICTION COLLINS` (`IBOT=2`) | `2` | **`gpu-validated`** | Collins |\n"
               "| **Curv** | `OPTG=3`, `IBOT=4` | ok | **`gpu-implemented`** |\n")
    good_llms = ("- **`gpu-validated` (2 explicit rows / 3 census values):**\n  `friction.ibot=2`, `propagation.scheme=PROPSC=1`.\n"
                 "- **`gpu-implemented` (2 rows; ...):**\n")
    # negative fixtures assembled at run time so a grep of the exported tree for the stale phrases stays clean
    Q61 = '"6' + '1"'
    D61 = "(default `" + Q61 + "` in `v2.0.0`)"
    cases = [
        ("good", 0, {"feature-matrix.md": good_fm, "llms-full.txt": good_llms, "x.md": "All 9 charts on this site; the 5 render_v2_charts.py charts"}),
        ("ibot2_implemented", 1, {"feature-matrix.md": good_fm.replace("(`IBOT=2`) | `2` | **`gpu-validated`**", "(`IBOT=2`) | `2` | **`gpu-implemented`**")}),
        ("group_row_wrong", 1, {"feature-matrix.md": good_fm.replace("`OPTG=3`, `IBOT=4`", "`OPTG=3`, `IBOT=2`")}),
        ("row_accounting", 1, {"feature-matrix.md": good_fm.replace("`2` gpu-validated", "`3` gpu-validated")}),
        ("llms_22_rows", 1, {"llms-full.txt": good_llms.replace("(2 explicit", "(22 explicit")}),
        ("llms_missing_row", 1, {"llms-full.txt": good_llms.replace("`friction.ibot=2`, ", "")}),
        ("llms_extra_row", 1, {"llms-full.txt": good_llms.replace("`friction.ibot=2`", "`friction.ibot=2|4`")}),
        ("llms_impl_count", 1, {"llms-full.txt": good_llms.replace("(2 rows;", "(3 rows;")}),
        ("v1_tag", 1, {"x.md": "ships with v1.0.0"}),
        ("v1x_roadmap", 1, {"x.md": "target `v1.x`"}),
        ("staged_22_25", 1, {"x.md": "staged for the 22\u219225 validated-row promotion"}),
        ("bibtex_1", 1, {"x.md": "  version = {1.0.0},"}),
        ("all_8_charts", 1, {"x.md": "All 8 SVG & PNG charts"}),
        ("render_all_4", 1, {"x.md": "# 2. Render all 4 publication-grade SVG charts"}),
        ("v2_count", 1, {"x.md": "the 4 render_v2_charts.py charts"}),
        ("badge_sm120", 1, {"x.md": "[![x](https://img.shields.io/badge/CUDA-sm__61_%7C_sm__120-059669)](y)"}),
        ("dissurf_pending", 1, {"x.md": "omitted pending the final 1-row kLaddsFixtures update"}),
        ("v1_historical_ok", 0, {"x.md": "| `v1.0.0` *(initial Stage-1 public release; superseded by `v2.0.0`)* |"}),
        # reverse sm_120 guard: after a "61;120" promotion every 'pending' sm_120 claim is stale (badge, prose, table cell)
        ("promo_badge_pending", 1, {"x.md": "[![CUDA validated: sm_61 (sm_120 pending)](https://img.shields.io/badge/"
                                             "CUDA_validated-sm__61_%7C_sm__120_pending-059669?style=flat-square)](y)"}, ["61", "120"]),
        ("promo_prose_pending", 1, {"x.md": "- **RTX 5090 (`sm_120`): pending `[U]`.** Its hero receipt is produced by the slot"}, ["61", "120"]),
        ("promo_table_pending", 1, {"x.md": "| **Release architectures** | **`sm_61` validated; `sm_120` promotion pending `[U]`** | x |"}, ["61", "120"]),
        ("promo_preprom_wording", 1, {"x.md": "RTX 5090 (`sm_120`) numbers below come from pre-promotion validation builds"}, ["61", "120"]),
        ("promo_validated_ok", 0, {"x.md": "[![x](https://img.shields.io/badge/CUDA_validated-sm__61_%7C_sm__120-059669)](y)\n"
                                           "| **Release architectures** | **`sm_61` + `sm_120` validated** | x |"}, ["61", "120"]),
        ("unpromoted_pending_ok", 0, {"x.md": "- **RTX 5090 (`sm_120`): pending `[U]`.**"}, ["61"]),
        # R3 A2: timed-solve counts are never CRC-verified denominators
        ("crc_0_of_6386", 1, {"x.md": "`0" + "/6,386` CRC mismatches"}),
        ("crc_0_of_2721_spaced", 1, {"x.md": "`0 / 2,721` CRC mismatches"}),
        ("crc_6386_crc", 1, {"x.md": "6,386 CRC-verified copies"}),
        ("crc_over_9107", 1, {"x.md": "**`0` CRC mismatches over `9,107` timed batched solves**"}),
        ("crc_scoped_ok", 0, {"x.md": "`0` CRC mismatches across `4,100` CRC-verified copies out of `9,107` timed batched solves "
                                      "= `2,721` + `6,386`; `0/907`, `0/3,193`"}),
        # R3 A3: release-admission guidance must match the compiled "61;120" default
        ("default_61_only", 1, {"x.md": D61}, ["61", "120"]),
        ("cmake_61_only", 1, {"x.md": "release binaries compile with `SWG_VALIDATED_CUDA_ARCHS=" + Q61 + "` so"}, ["61", "120"]),
        ("post_v2_sm120_promo", 1, {"x.md": "| **post-`v2.0.0`** | rows; formal `sm_120` (RTX 5090) promotion into X |"}, ["61", "120"]),
        ("unsealed_range_sm120", 1, {"x.md": "on a newer GPU (`sm_80`\u2013`sm_120`)"}, ["61", "120"]),
        ("default_61_120_ok", 0, {"x.md": '(default `"61;120"` in `v2.0.0`) on another GPU (e.g. `sm_80`, `sm_89`)\n'
                                          "| **post-`v2.0.0`** | promotion of additional CUDA architectures (e.g., `sm_80`/`sm_89`) |"},
         ["61", "120"]),
        ("default_61_before_promo_ok", 0, {"x.md": D61}, ["61"]),
    ]
    bad = []
    with tempfile.TemporaryDirectory(prefix="swg_check_docs_") as td:
        for name, want, docs, *archs in cases:
            paths = []
            for fn, body in docs.items():
                pth = os.path.join(td, name + "_" + fn)
                with open(pth, "w", encoding="utf-8") as f:
                    f.write(body)
                paths.append(pth)
            errs = []
            check_stale_claims(errs, files=paths, rows=rows, matrix_counts=mc, validated_archs=(archs[0] if archs else ["61"]), chart_stems=stems)
            got = 1 if errs else 0
            if got != want:
                bad.append((name, errs))
    # R3 A4: internal reference probes (tokens assembled at run time so this shipped script stays clean itself)
    led, rid, fnd = "led" + "ger L0" + "428", "E" + "35", "FIND" + "INGS.md"
    ref_cases = [
        ("ref_ledger", 1, f"# attested (same tarball; {rid}, {led})"),
        ("ref_ledger_id_bare", 1, "Merges #43-#45 (L0" + "290-L0" + "292)"),
        ("ref_findings", 1, f"see {fnd}"),
        ("ref_rule_id", 1, f"host rule {rid}"),
        ("ref_sci_exponent_ok", 0, "limit 1" + rid + " and 2.5" + rid + " and 0x" + rid[1:] + " and #" + rid + "A2B3"),
        ("ref_clean_ok", 0, "# cross-host serial builds attested against the pinned oracle (verified bit-identical outputs)"),
    ]
    with tempfile.TemporaryDirectory(prefix="swg_check_docs_ref_") as td:
        for name, want, body in ref_cases:
            pth = os.path.join(td, name + ".md")
            with open(pth, "w", encoding="utf-8") as f:
                f.write(body + "\n")
            errs = []
            check_internal_refs(errs, files=[pth])
            if (1 if errs else 0) != want:
                bad.append((name, errs))
    # R4 P2-3: user-manual CRC disclosure (scope + both counts per card + combined)
    sys.path.insert(0, SCRIPT_DIR)
    import render_v2_charts as R  # noqa: E402
    mc2 = [("sm_61", {"status": "measured", "gpu": "NVIDIA GeForce GTX 1080 Ti", "cases_verified": 907, "cases_timed_solves": 2721,
                      "timed_runs_per_batch": 3, "crc_check_scope": R.HERO_CRC_SCOPE, "crc_mismatches": 0,
                      "peak_speedup_vs_serial": 96.48, "peak_batch": 396, "receipt_sha256": "b" * 64}),
           ("sm_120", {"status": "measured", "gpu": "NVIDIA GeForce RTX 5090", "cases_verified": 3193, "cases_timed_solves": 6386,
                       "timed_runs_per_batch": 2, "crc_check_scope": R.HERO_CRC_SCOPE, "crc_mismatches": 0,
                       "peak_speedup_vs_serial": 1079.2, "peak_batch": 1024, "receipt_sha256": "c" * 64})]
    hb2 = R.hero_crc_bullets({"cards": dict(mc2)})
    good_um = hb2["sm_61"] + "\n\n| table |\n\n" + hb2["sm_120"] + "\n\n" + hb2["combined"] + "\n"

    def swap_runs(t):   # R5 P3-3 Sol mutation 1: swap the two cards' repeat counts (3 <-> 2)
        return (t.replace("`3` timed repeats (`runs=3`)", "\0").replace("`2` timed repeats (`runs=2`)", "`3` timed repeats (`runs=3`)")
                .replace("\0", "`2` timed repeats (`runs=2`)"))

    def first_repeat_61(t):   # R5 P3-3 Sol mutation 2: sm_61 CRCs claimed on the first timed repeat
        k = t.index("(`sm_61`) CRC verification")
        return t[:k] + t[k:].replace("**final timed repeat**", "**first timed repeat**", 1)
    def before_final_61(t):   # R6 P4-3 Sol Pass-4 mutation 1 (GTX 1080 Ti bullet only)
        k = t.index("(`sm_61`) CRC verification")
        return t[:k] + t[k:].replace("CRCs are captured on the **final timed repeat**", "CRCs are captured before the final timed repeat", 1)

    def every_repeat_120(t):   # R6 P4-3 Sol Pass-4 mutation 2 (RTX 5090 bullet only)
        k = t.index("(`sm_120`) CRC verification")
        return t[:k] + t[k:].replace("CRCs are captured on the **final timed repeat**",
                                     "CRCs are captured on every timed repeat, including the final timed repeat", 1)
    um_cases = [
        ("um_disclosure_ok", 0, good_um),
        ("um_every_member_no_scope", 1, good_um.replace("**final timed repeat**", "every repeat")),
        ("um_missing_timed_count", 1, good_um.replace(" across `2,721` timed solves", "")),
        ("um_missing_combined", 1, good_um.replace("Combined over both cards", "Overall")),
        ("um_wrong_runs", 1, good_um.replace("`3` timed repeats (`runs=3`)", "`1` timed repeats (`runs=1`)")),
        ("um_r5_swap_repeat_counts", 1, swap_runs(good_um)),
        ("um_r5_sm61_first_timed_repeat", 1, first_repeat_61(good_um)),
        ("um_r5_sm61_warmup_scope", 1, good_um.replace("**final timed repeat** at each batch size: `907`",
                                                       "**final timed repeat** (after warmup) at each batch size: `907`")),
        ("um_r5_counts_moved_to_other_card", 1, good_um.replace("`907` CRC-verified copies across `2,721` timed solves on `sm_61`",
                                                                "`907` CRC-verified copies").replace(
            "\n\nCombined", " `907` CRC-verified copies across `2,721` timed solves on `sm_61`.\n\nCombined")),
        ("um_r6_sm61_before_final_repeat", 1, before_final_61(good_um)),
        ("um_r6_sm120_every_repeat_incl_final", 1, every_repeat_120(good_um)),
        ("um_r6_extra_conflicting_line", 1, good_um + "\nOn `sm_61` the CRCs are captured on every timed repeat.\n"),
        ("um_r6_extra_card_name_conflict", 1, good_um + "\nThe RTX 5090 CRCs were checked after warmup.\n"),
        ("um_r6_canonical_wrapped", 1, good_um.replace("; the per-case CRCs", ";\n  the per-case CRCs", 1)),
        ("um_r6_canonical_line_with_suffix", 1, good_um.replace(hb2["sm_61"], hb2["sm_61"] + " Also first.", 1)),
        ("um_r5_bullet_missing", 1, good_um.replace("(`sm_120`) CRC verification:", "(`sm_120`) results:")),
        ("um_r5_bullet_duplicated", 1, good_um + "\n" + good_um[:good_um.index("| table |")]),
    ]
    # the same two Sol mutations applied to the SHIPPED user-manual.md with the shipped benchmarks.json cards
    um_path = os.path.join(REPO_ROOT, "docs/site/user-manual.md")
    if os.path.isfile(um_path) and os.path.isfile(DATA_PATH):
        real = open(um_path, encoding="utf-8").read()
        rmeas = [(a, c) for a, c in load_strict(DATA_PATH)["hero_vram"]["cards"].items() if c.get("status") == "measured"]
        rbad = []
        if check_manual_crc_disclosure(real, rmeas):
            rbad.append(("real_ok", check_manual_crc_disclosure(real, rmeas)))
        if swap_runs(real) == real or not check_manual_crc_disclosure(swap_runs(real), rmeas):
            rbad.append(("real_swap_repeat_counts", "not detected"))
        if not check_manual_crc_disclosure(first_repeat_61(real), rmeas):
            rbad.append(("real_sm61_first_timed_repeat", "not detected"))
        for nm, fn in (("real_r6_sm61_before_final_repeat", before_final_61), ("real_r6_sm120_every_repeat", every_repeat_120)):
            if fn(real) == real or not check_manual_crc_disclosure(fn(real), rmeas):
                rbad.append((nm, "not detected"))
        bad.extend(rbad)
        # R7: `--root DIR` must check DIR's files, not this script's repo: copy the doc tree, mutate the copy only
        rbad.clear()

        def _tree_snap(root_dir):
            snap = {}
            for rdir, rdirs, rfiles in os.walk(root_dir):
                rdirs.sort()
                for fn in sorted(rfiles):
                    fp = os.path.join(rdir, fn)
                    snap[os.path.relpath(fp, root_dir)] = hashlib.sha256(open(fp, "rb").read()).hexdigest()
            return snap

        with tempfile.TemporaryDirectory(prefix="swg_check_docs_root_") as td:
            for rel in ("docs", "mkdocs.yml", "README.md", "README_PUBLIC.md", "CHANGELOG.md", "LICENSE", "NOTICE",
                        "features.yaml", "CMakeLists.txt", os.path.join(".github", "workflows", "docs.yml"),
                        os.path.join("tests", "__init__.py"), os.path.join("tests", "lib"), os.path.join("oracle", "SHA256SUMS")):
                src = os.path.join(REPO_ROOT, rel)
                if os.path.isdir(src):
                    shutil.copytree(src, os.path.join(td, rel), ignore=shutil.ignore_patterns("__pycache__"))
                elif os.path.isfile(src):
                    os.makedirs(os.path.dirname(os.path.join(td, rel)), exist_ok=True)
                    shutil.copy2(src, os.path.join(td, rel))
            tum = os.path.join(td, "docs", "site", "user-manual.md")

            def run_root():
                r = subprocess.run([sys.executable, "-I", "-B", os.path.abspath(__file__), "--root", td],
                                   capture_output=True, text=True, check=False, timeout=300)
                return r.returncode, r.stderr

            snap_priv_before = _tree_snap(td)
            rc0, e0 = run_root()
            snap_priv_after = _tree_snap(td)
            if rc0 != 0 or snap_priv_before != snap_priv_after:
                rbad.append(("root_copy_ok", f"rc={rc0} mutated={snap_priv_before != snap_priv_after} {e0.strip()[-250:]}"))
            for nm, fn in (("root_r7_sm61_before_final_repeat", before_final_61),
                           ("root_r7_sm120_every_repeat", every_repeat_120)):
                with open(tum, "w", encoding="utf-8") as f:
                    f.write(fn(real))
                rc1, e1 = run_root()
                if fn(real) == real or rc1 != 1 or "user-manual" not in e1:
                    rbad.append((nm, f"rc={rc1}"))
            with open(tum, "w", encoding="utf-8") as f:
                f.write(real)
            # Critique #8 §2 private-tree image tamper probes: missing PNG & stale sm_61-only PNG while SVG stays fresh
            sp_svg = os.path.join(td, "docs", "site", "assets", "charts", "speedup_single_run.svg")
            sp_png = os.path.join(td, "docs", "site", "assets", "charts", "speedup_single_run.png")
            orig_sp_png = open(sp_png, "rb").read()
            stale_sp_svg_txt = open(sp_svg, encoding="utf-8").read().replace("strict, sm_61 &amp; sm_120", "strict, sm_61")
            stale_sp_svg_tmp = os.path.join(td, "_stale_sp.svg")
            stale_sp_png_tmp = os.path.join(td, "_stale_sp.png")
            with open(stale_sp_svg_tmp, "w", encoding="utf-8") as f:
                f.write(stale_sp_svg_txt)
            subprocess.run(["magick", "-background", "white", "-density", "144", stale_sp_svg_tmp,
                            "-strip", "-define", "png:exclude-chunk=tEXt,zTXt,iTXt,date,time",
                            "-define", "png:compression-level=9", stale_sp_png_tmp], check=True, capture_output=True)
            stale_sp_png_bytes = open(stale_sp_png_tmp, "rb").read()
            os.remove(stale_sp_svg_tmp)
            os.remove(stale_sp_png_tmp)
            os.remove(sp_png)
            rc_mp, e_mp = run_root()
            if rc_mp != 1 or "missing required committed PNG speedup_single_run.png" not in e_mp:
                rbad.append(("root_priv_missing_png", f"rc={rc_mp} {e_mp.strip()[-200:]}"))
            with open(sp_png, "wb") as f:
                f.write(stale_sp_png_bytes)
            rc_sp, e_sp = run_root()
            if stale_sp_png_bytes == orig_sp_png or rc_sp != 1 or "committed speedup_single_run.png differs" not in e_sp:
                rbad.append(("root_priv_stale_png", f"rc={rc_sp} {e_sp.strip()[-200:]}"))
            with open(sp_png, "wb") as f:
                f.write(orig_sp_png)
            # R8 (Pass-5 #1) + Critique #8 §2 export-layout probes (README_PUBLIC.md promoted -> README.md, runbooks stripped)
            rp, rr = os.path.join(td, "README_PUBLIC.md"), os.path.join(td, "README.md")
            if os.path.isfile(rp):
                os.replace(rp, rr)
            rb_dir = os.path.join(td, "docs", "runbooks")
            if os.path.isdir(rb_dir):
                shutil.rmtree(rb_dir)
            snap_exp_before = _tree_snap(td)
            rc_exp_ok, e_exp_ok = run_root()
            snap_exp_after = _tree_snap(td)
            if rc_exp_ok != 0 or snap_exp_before != snap_exp_after:
                rbad.append(("root_export_readonly_ok", f"rc={rc_exp_ok} mutated={snap_exp_before != snap_exp_after} {e_exp_ok.strip()[-250:]}"))
            # Export negative 1: promoted row as SWG_ADMIT=implemented + A4 mixed spaced switch (IBOT = 3 alongside OPTG=3, ICUR=1)
            aig = os.path.join(td, "docs", "site", "ai-agent-guide.md")
            orig_aig = open(aig, encoding="utf-8").read()
            with open(aig, "w", encoding="utf-8") as f:
                f.write(orig_aig.replace("`ITRIAD=2`, `OPTG=3`, `ICUR=1`", "`IBOT=2/3`, `VARFR`"))
            rc_ea, e_ea = run_root()
            if rc_ea != 1 or "admit-example" not in e_ea:
                rbad.append(("root_export_promoted_admit", f"rc={rc_ea} {e_ea.strip()[-200:]}"))
            with open(aig, "w", encoding="utf-8") as f:
                f.write(orig_aig)
            with open(tum, "w", encoding="utf-8") as f:
                f.write(real.replace("`ITRIAD=2`, `OPTG=3`, `ICUR=1`", "`IBOT = 3`, `OPTG=3`, `ICUR=1`"))
            rc_ms, e_ms = run_root()
            if rc_ms != 1 or "admit-example" not in e_ms:
                rbad.append(("root_export_mixed_spaced_admit", f"rc={rc_ms} {e_ms.strip()[-200:]}"))
            with open(tum, "w", encoding="utf-8") as f:
                f.write(real)
            # Export negative 2: one-arch substitution, extra sm_80 arch, and deadbee commit in benchmarks.json footnotes.varfr
            bj = os.path.join(td, "docs", "site", "data", "benchmarks.json")
            orig_bj = open(bj, encoding="utf-8").read()
            with open(bj, "w", encoding="utf-8") as f:
                f.write(orig_bj.replace("strict, sm_61 and sm_120", "strict, sm_61"))
            rc_eb, e_eb = run_root()
            if rc_eb != 1 or "footnotes.varfr" not in e_eb:
                rbad.append(("root_export_one_arch_varfr", f"rc={rc_eb} {e_eb.strip()[-200:]}"))
            with open(bj, "w", encoding="utf-8") as f:
                f.write(orig_bj.replace("strict, sm_61 and sm_120", "strict, sm_61, sm_80 and sm_120"))
            rc_e80, e_e80 = run_root()
            if rc_e80 != 1 or "footnotes.varfr" not in e_e80:
                rbad.append(("root_export_extra_sm80_varfr", f"rc={rc_e80} {e_e80.strip()[-200:]}"))
            with open(bj, "w", encoding="utf-8") as f:
                f.write(orig_bj.replace("ran at 40fe94f on the validation build", "ran at deadbee on the validation build"))
            rc_edb, e_edb = run_root()
            if rc_edb != 1 or "40fe94f" not in e_edb:
                rbad.append(("root_export_varfr_deadbee", f"rc={rc_edb} {e_edb.strip()[-200:]}"))
            with open(bj, "w", encoding="utf-8") as f:
                f.write(orig_bj)
            # Export CI-mode (--ci-svg-only without magick): passes clean, fails on stale SVG / missing PNG / tEXt PNG
            no_magick_ci_env = dict(os.environ, PATH="/nonexistent_swg_path")

            def run_root_ci():
                r = subprocess.run([sys.executable, "-I", "-B", os.path.abspath(__file__), "--root", td, "--ci-svg-only"],
                                   env=no_magick_ci_env, capture_output=True, text=True, check=False, timeout=180)
                return r.returncode, r.stderr

            snap_ci_before = _tree_snap(td)
            rc_ci_ok, e_ci_ok = run_root_ci()
            snap_ci_after = _tree_snap(td)
            if rc_ci_ok != 0 or snap_ci_before != snap_ci_after:
                rbad.append(("root_export_ci_svg_only_ok", f"rc={rc_ci_ok} mut={snap_ci_before != snap_ci_after} {e_ci_ok.strip()[-200:]}"))
            orig_sp_svg_txt = open(sp_svg, encoding="utf-8").read()
            open(sp_svg, "w", encoding="utf-8").write(stale_sp_svg_txt)
            rc_ci_sv, e_ci_sv = run_root_ci()
            if rc_ci_sv != 1 or "committed speedup_single_run.svg differs" not in e_ci_sv:
                rbad.append(("root_export_ci_stale_svg", f"rc={rc_ci_sv} {e_ci_sv.strip()[-200:]}"))
            open(sp_svg, "w", encoding="utf-8").write(orig_sp_svg_txt)
            os.remove(sp_png)
            rc_ci_mp, e_ci_mp = run_root_ci()
            if rc_ci_mp != 1 or "missing required committed PNG speedup_single_run.png" not in e_ci_mp:
                rbad.append(("root_export_ci_missing_png", f"rc={rc_ci_mp} {e_ci_mp.strip()[-200:]}"))
            txt_chunk_ci = R._png_chunk(b"tEXt", b"Comment\x00ci")
            open(sp_png, "wb").write(orig_sp_png[:-12] + txt_chunk_ci + orig_sp_png[-12:])
            rc_ci_tx, e_ci_tx = run_root_ci()
            if rc_ci_tx != 1 or "invalid/unverifiable PNG speedup_single_run.png" not in e_ci_tx:
                rbad.append(("root_export_ci_text_png", f"rc={rc_ci_tx} {e_ci_tx.strip()[-200:]}"))
            open(sp_png, "wb").write(orig_sp_png)
            # Export negative 3: stale sm_61-only PNG on export layout (strict mode)
            with open(sp_png, "wb") as f:
                f.write(stale_sp_png_bytes)
            rc_es, e_es = run_root()
            if rc_es != 1 or "committed speedup_single_run.png differs" not in e_es:
                rbad.append(("root_export_stale_png", f"rc={rc_es} {e_es.strip()[-200:]}"))
            with open(sp_png, "wb") as f:
                f.write(orig_sp_png)
            # Export negative 4: unqualified RTX measurement sentence + R8 scaling-guide strip on README.md
            if os.path.isfile(rr):
                with open(rr, encoding="utf-8") as f:
                    rtxt = f.read()
                unq = rtxt.replace("RTX 5090 (`sm_120`) single-run (`B=1`) timings in this table come from development run",
                                   "RTX 5090 (`sm_120`) measurements come from development run")
                with open(rr, "w", encoding="utf-8") as f:
                    f.write(unq)
                rc_ur, e_ur = run_root()
                if unq == rtxt or rc_ur != 1 or "rtx-scope" not in e_ur:
                    rbad.append(("root_export_unqualified_rtx", f"rc={rc_ur} {e_ur.strip()[-200:]}"))
                stripped = SCALING_RE.sub("Batch Sizing", rtxt).replace(
                    "#scaling-and-batch-planning-guide", "#batch-sizing-guide")
                with open(rr, "w", encoding="utf-8") as f:
                    f.write(stripped)
                rc2, e2 = run_root()
                if stripped == rtxt or rc2 != 1 or "README.md: missing the scaling" not in e2:
                    rbad.append(("root_r8_export_readme_scaling", f"rc={rc2}"))
            else:
                rbad.append(("root_r8_export_readme_scaling", "no README.md"))
        bad.extend(rbad)
        um_cases = um_cases + [("real_ok", 0, ""), ("real_swap", 1, ""), ("real_first", 1, ""), ("real_r6_61", 1, ""),
                               ("real_r6_120", 1, ""), ("root_ok", 0, ""), ("root_r7_61", 1, ""), ("root_r7_120", 1, ""),
                               ("root_priv_missing_png", 1, ""), ("root_priv_stale_png", 1, ""),
                               ("root_export_readonly_ok", 0, ""), ("root_export_promoted_admit", 1, ""),
                               ("root_export_mixed_spaced_admit", 1, ""), ("root_export_one_arch_varfr", 1, ""),
                               ("root_export_extra_sm80_varfr", 1, ""), ("root_export_varfr_deadbee", 1, ""),
                               ("root_export_ci_svg_only_ok", 0, ""), ("root_export_ci_stale_svg", 1, ""),
                               ("root_export_ci_missing_png", 1, ""), ("root_export_ci_text_png", 1, ""),
                               ("root_export_stale_png", 1, ""), ("root_export_unqualified_rtx", 1, ""),
                               ("root_r8_export", 1, "")]
        um_real_extra = 23
    else:
        um_real_extra = 0
    for name, want, body in um_cases[:len(um_cases) - um_real_extra]:
        if (1 if check_manual_crc_disclosure(body, mc2) else 0) != want:
            bad.append((name, check_manual_crc_disclosure(body, mc2)))
    # Critique #6: GitHub README slugs + 47-gpu-validated arch summaries (synthetic fixtures)
    gh_cases = [
        ("gh_amp_single_dash", 1, "see [g](#scaling-batch-planning-guide)\n\n## Scaling & Batch Planning Guide\n"),
        ("gh_amp_double_dash_ok", 0, "see [g](#scaling--batch-planning-guide)\n\n## Scaling & Batch Planning Guide\n"),
        ("gh_and_ok", 0, "see [g](#scaling-and-batch-planning-guide)\n\n## Scaling and Batch Planning Guide\n"),
        ("gh_explicit_id_ignored", 1, "see [g](#sbp)\n\n## Scaling and Batch Planning Guide {#sbp}\n"),
        ("gh_duplicate_suffix_ok", 0, "see [g](#notes-1)\n\n## Notes\n\n## Notes\n"),
    ]
    with tempfile.TemporaryDirectory(prefix="swg_check_docs_gh_") as td:
        for name, want, body in gh_cases:
            os.makedirs(os.path.join(td, name))
            pth = os.path.join(td, name, "README.md")
            with open(pth, "w", encoding="utf-8") as f:
                f.write(body)
            anchors = collect_anchors(pth)
            broken = [t for t in re.findall(r"\]\(#([^)]+)\)", body) if t not in anchors]
            if (1 if broken else 0) != want:
                bad.append((name, broken, sorted(anchors)))
    stale = "- **`47` gpu-validated** (x): `0` bit differences (`strict` FP, `sm_61`).\n"
    fresh = "- **`47` gpu-validated** (x): `0` bit differences (`strict` FP, `sm_61` and `sm_120`).\n"
    row_stale = "| **Validated GPU paths** | **`strict`, `sm_61`** | x |\n"
    row_fresh = "| **Validated GPU paths** | **`strict`, `sm_61` + `sm_120`** | x |\n"
    afiles = ("README.md", "index.md", "ai-agent-guide.md", "llms-full.txt")
    arch_cases = [("arch_all_fresh_ok", 0, {}, ["61", "120"]),
                  ("arch_pre_promo_ok", 0, {"README.md": stale + row_stale, "index.md": stale, "ai-agent-guide.md": stale,
                                            "llms-full.txt": stale}, ["61"])]
    arch_cases += [(f"arch_stale_{fn}", 1, {fn: stale + (row_fresh if fn == "README.md" else "")}, ["61", "120"]) for fn in afiles]
    arch_cases += [("arch_stale_readme_row", 1, {"README.md": fresh + row_stale}, ["61", "120"]),
                   ("arch_readme_row_missing", 1, {"README.md": fresh}, ["61", "120"])]
    arch_cases += [("arch_sm1200_not_sm120", 1, {"index.md": fresh.replace("sm_120", "sm_1200")}, ["61", "120"]),
                   ("arch_extra_sm80", 1, {"index.md": fresh.replace("sm_120", "sm_80 and sm_120")}, ["61", "120"]),
                   ("arch_bullet_missing", 1, {"ai-agent-guide.md": "no summary here\n"}, ["61", "120"])]
    with tempfile.TemporaryDirectory(prefix="swg_check_docs_arch_") as td:
        for name, want, over, archs in arch_cases:
            paths = []
            for fn in afiles:
                pth = os.path.join(td, fn) if fn == "README.md" else os.path.join(td, name + "_" + fn)
                if fn == "README.md":
                    os.makedirs(os.path.join(td, name), exist_ok=True)
                    pth = os.path.join(td, name, fn)
                with open(pth, "w", encoding="utf-8") as f:
                    f.write(over.get(fn, fresh + (row_fresh if fn == "README.md" else "")))
                paths.append(pth)
            errs = []
            check_summary_archs(errs, files=paths, validated_archs=archs)
            if (1 if errs else 0) != want:
                bad.append((name, errs))
    # the same stale mutation applied to each SHIPPED summary file with the shipped CMakeLists.txt archs
    real_arch = []
    for rel in (README_REL,) + SUMMARY_ARCH_FILES:
        p = os.path.join(REPO_ROOT, rel)
        if not os.path.isfile(p):
            continue
        txt = open(p, encoding="utf-8").read()
        mut = re.sub(r"(\*\*`47` gpu-validated\*\*.*?)`sm_61` (?:and|\+) `sm_120`", r"\1`sm_61`", txt)
        mut_row = re.sub(r"(?m)^(\| \*\*Validated GPU paths\*\* \|.*?)`sm_61` (?:and|\+) `sm_120`", r"\1`sm_61`", txt)
        with tempfile.TemporaryDirectory(prefix="swg_check_docs_rarch_") as td:
            variants = [("ok", txt, 0), ("stale", mut, 1)] + ([("stale_row", mut_row, 1)] if rel == README_REL else [])
            if rel == README_REL:   # R3 A4: deleted bullet (row kept) and unbackticked sm_61-only bullet both FAIL
                no_bullet = "".join(l for l in txt.splitlines(True) if not BULLET_47_RE.search(l))
                plain = re.sub(r"\*\*`47` gpu-validated\*\*(.*?)`sm_61` (?:and|\+) `sm_120`", r"**47 gpu-validated**\1`sm_61`", txt)
                variants += [("no_bullet", no_bullet, 1), ("plain_stale", plain, 1)]
            for nm, body, want in variants:
                pth = os.path.join(td, nm, os.path.basename(rel)) if rel == README_REL else os.path.join(td, nm + ".md")
                os.makedirs(os.path.dirname(pth), exist_ok=True)
                with open(pth, "w", encoding="utf-8") as f:
                    f.write(body)
                errs = []
                check_summary_archs(errs, files=[pth])
                if (1 if errs else 0) != want or (want and body == txt):
                    bad.append((f"real_arch_{nm}_{rel}", errs))
                real_arch.append((f"real_arch_{nm}_{rel}", want, ""))
    # Critique #8 §2 negative probes: SWG_ADMIT examples, benchmarks.json metadata/footnotes, RTX scope, missing rasterizer, chart parity
    import copy
    f2_probes = []
    admit_rows = yaml_rows() if os.path.isfile(FEATURES_YAML) else {
        ("friction.ibot", "2"): "gpu-validated", ("friction.ibot", "3"): "gpu-validated",
        ("friction.varfr", "1"): "gpu-validated", ("triads.itriad", "2"): "gpu-implemented",
        ("triads.itriad", "5"): "gpu-validated", ("grid.type", "curvilinear"): "gpu-implemented",
        ("current.icur", "1"): "gpu-implemented",
    }
    admit_syn = [
        ("admit_good_ok", 0, "| `SWG_ADMIT` | `implemented` | Admit `gpu-implemented` rows (e.g. `ITRIAD=2`, `OPTG=3`, `ICUR=1`). |\n", True),
        ("admit_ibot23_promoted", 1, "| `SWG_ADMIT` | `implemented` | Admit `gpu-implemented` rows (e.g. `IBOT=2/3`, unsealed archs). |\n", True),
        ("admit_mixed_spaced_ibot3", 1, "| `SWG_ADMIT` | `implemented` | Admit `gpu-implemented` rows (e.g. `IBOT = 3`, `OPTG=3`, `ICUR=1`). |\n", True),
        ("admit_mixed_spaced_ibot23", 1, "| `SWG_ADMIT` | `implemented` | Admit `gpu-implemented` rows (e.g. `IBOT = 2 / 3`, `OPTG=3`, `ICUR=1`). |\n", True),
        ("admit_mixed_lower_ibot3", 1, "| `SWG_ADMIT` | `implemented` | Admit `gpu-implemented` rows (e.g. `ibot = 3`, `OPTG=3`, `ICUR=1`). |\n", True),
        ("admit_mixed_unknown_rowid_99", 1, "| `SWG_ADMIT` | `implemented` | Admit `gpu-implemented` rows (e.g. `friction.ibot = 99`, `OPTG=3`, `ICUR=1`). |\n", True),
        ("admit_mixed_itriad_pipe_5", 1, "| `SWG_ADMIT` | `implemented` | Admit `gpu-implemented` rows (e.g. `ITRIAD=2 | 5`, `OPTG=3`, `ICUR=1`). |\n", True),
        ("admit_mixed_itriad_esc_pipe_5", 1, "| `SWG_ADMIT` | `implemented` | Admit `gpu-implemented` rows (e.g. `ITRIAD=2 \\| 5`, `OPTG=3`, `ICUR=1`). |\n", True),
        ("admit_mixed_unparsed_suffix", 1, "| `SWG_ADMIT` | `implemented` | Admit `gpu-implemented` rows (e.g. `ITRIAD=2 foo`, `OPTG=3`, `ICUR=1`). |\n", True),
        ("admit_mixed_unknown_switch", 1, "| `SWG_ADMIT` | `implemented` | Admit `gpu-implemented` rows (e.g. `FOOBAR=1`, `OPTG=3`, `ICUR=1`). |\n", True),
        ("admit_mixed_unknown_sw_val", 1, "| `SWG_ADMIT` | `implemented` | Admit `gpu-implemented` rows (e.g. `IBOT=99`, `OPTG=3`, `ICUR=1`). |\n", True),
        ("admit_mixed_lower_varfr", 1, "| `SWG_ADMIT` | `implemented` | Admit `gpu-implemented` rows (e.g. `varfr`, `OPTG=3`, `ICUR=1`). |\n", True),
        ("admit_varfr_bare_promoted", 1, "| `SWG_ADMIT` | `implemented` | Admit `gpu-implemented` rows (`VARFR`, unsealed archs). |\n", True),
        ("admit_varfr1_promoted", 1, "- `SWG_ADMIT=implemented`: admit `gpu-implemented` rows (e.g. `VARFR=1`, unsealed CUDA arch).\n", True),
        ("admit_itriad5_promoted", 1, "- `SWG_ADMIT=implemented`: admit `gpu-implemented` rows (`ITRIAD=5`).\n", True),
        ("admit_rowid_promoted", 1, "- `SWG_ADMIT=implemented`: admit `gpu-implemented` rows (`friction.ibot=2`).\n", True),
        ("admit_rowid_spaced_promoted", 1, "- `SWG_ADMIT=implemented`: admit `gpu-implemented` rows (`friction.ibot = 2`, `OPTG=3`).\n", True),
        ("admit_deleted_line", 1, "| `SWG_FALLBACK` | `cpu` | Fallback mode. |\n", True),
        ("admit_no_examples", 1, "| `SWG_ADMIT` | `implemented` | Admit `gpu-implemented` rows (unsealed archs). |\n", True),
        ("admit_hist_footnote_ok", 0, "Madsen (`IBOT=3`) and Collins (`IBOT=2`) (`VARFR=1`) ran at `40fe94f` on the validation build (`SWG_ADMIT=implemented`).\n", False),
    ]
    with tempfile.TemporaryDirectory(prefix="swg_check_docs_f2_") as td:
        for nm, want, body, req in admit_syn:
            pth = os.path.join(td, nm + ".md")
            with open(pth, "w", encoding="utf-8") as f:
                f.write(body)
            errs = []
            check_admit_examples(errs, files=[pth], rows=admit_rows, require_all_files=req)
            if (1 if errs else 0) != want:
                bad.append((nm, errs))
            f2_probes.append((nm, want, ""))
        # Mutate each of the 3 shipped SWG_ADMIT teaching files
        for rel in ADMIT_TEACHING_FILES:
            p = os.path.join(REPO_ROOT, rel)
            if not os.path.isfile(p):
                continue
            txt = open(p, encoding="utf-8").read()
            mut_ibot = txt.replace("`ITRIAD=2`, `OPTG=3`, `ICUR=1`", "`IBOT=2/3`, `VARFR=1`")
            mut_del = "".join(ln for ln in txt.splitlines(True) if not ADMIT_TEACH_RE.search(ln))
            for suf, body, want in (("ok", txt, 0), ("promoted", mut_ibot, 1), ("deleted", mut_del, 1)):
                pth = os.path.join(td, f"{os.path.basename(rel)}_{suf}.md")
                with open(pth, "w", encoding="utf-8") as f:
                    f.write(body)
                errs = []
                check_admit_examples(errs, files=[pth], rows=admit_rows, require_all_files=True)
                if (1 if errs else 0) != want or (want and body == txt):
                    bad.append((f"real_admit_{suf}_{rel}", errs))
                f2_probes.append((f"real_admit_{suf}_{rel}", want, ""))
        # Benchmarks metadata + footnote invariants (deletion, one-arch substitution, dev label, lost historical scope)
        if os.path.isfile(DATA_PATH):
            bbase = load_strict(DATA_PATH)
            def _bmut(nm, fn, want=1, archs=None):
                d = copy.deepcopy(bbase)
                fn(d)
                errs = []
                check_benchmarks(errs, data=d, validated_archs=(archs or ["61", "120"]))
                if (1 if errs else 0) != want:
                    bad.append((nm, errs))
                f2_probes.append((nm, want, ""))
            _bmut("bench_real_ok", lambda d: None, want=0)
            _bmut("bench_sm120_short_dev", lambda d: d["gpus"]["sm_120"].__setitem__("short", "RTX 5090 (sm_120, dev)"))
            _bmut("bench_sm120_status_dev", lambda d: d["gpus"]["sm_120"].__setitem__("validation_status", "dev validation-build measurement at 82e536b"))
            _bmut("bench_sm120_card_deleted", lambda d: d["gpus"].pop("sm_120"))
            _bmut("bench_gpus_extra_sm80", lambda d: d["gpus"].__setitem__("sm_80", {"short": "A100 (sm_80)", "validation_status": "gpu-validated"}))
            _bmut("bench_varfr_sm61_only", lambda d: d["footnotes"].__setitem__("varfr", d["footnotes"]["varfr"].replace("sm_61 and sm_120", "sm_61")))
            _bmut("bench_varfr_extra_sm80", lambda d: d["footnotes"].__setitem__("varfr", d["footnotes"]["varfr"].replace("sm_61 and sm_120", "sm_61, sm_80 and sm_120")))
            _bmut("bench_varfr_wrong_commit_deadbee", lambda d: d["footnotes"].__setitem__("varfr", d["footnotes"]["varfr"].replace("40fe94f", "deadbee")))
            _bmut("bench_varfr_lost_val_build", lambda d: d["footnotes"].__setitem__("varfr", d["footnotes"]["varfr"].replace("validation build", "release build")))
            _bmut("bench_varfr_deleted", lambda d: d["footnotes"].pop("varfr"))
            _bmut("bench_dissurf_deleted", lambda d: d["footnotes"].pop("dissurf"))
            _bmut("bench_dissurf_lost_scope", lambda d: d["footnotes"].__setitem__("dissurf", "all decks pass"))
            _bmut("bench_sm120_fn_deleted", lambda d: d["footnotes"].pop("sm120"))
            _bmut("bench_sm120_fn_lost_82e536b", lambda d: d["footnotes"].__setitem__("sm120", "measured at 26d7b52 hero_vram"))
            _bmut("bench_sm120_fn_trailing_arch80", lambda d: d["footnotes"].__setitem__("sm120", d["footnotes"]["sm120"].replace("61;120", "61;120;80")))
            _bmut("bench_sm120_fn_dup_arch61", lambda d: d["footnotes"].__setitem__("sm120", d["footnotes"]["sm120"].replace("61;120", "61;120;61")))
            _bmut("bench_sm120_fn_only_61", lambda d: d["footnotes"].__setitem__("sm120", d["footnotes"]["sm120"].replace("61;120", "61")))
            _bmut("bench_scorecard_22row_lost", lambda d: d["fidelity_scorecard"][0].__setitem__("detail", "Byte-identical to serial SWAN 41.51"))
            _bmut("bench_row_sm120_lost_82e536b", lambda d: d["single_run"][6].__setitem__("evidence", "M6_FULLPHYS_SPEED @ 33c926b"))
        # Release arch + RTX scope + render_v2_charts header probes
        p_svg_stale = os.path.join(td, "svg_stale.svg")
        p_svg_extra = os.path.join(td, "svg_extra.svg")
        p_svg_ok = os.path.join(td, "svg_ok.svg")
        p_rv2_stale = os.path.join(td, "rv2_stale.py")
        p_rm_unq = os.path.join(td, "rm_unq.md")
        p_rm_noscope = os.path.join(td, "rm_noscope.md")
        open(p_svg_stale, "w", encoding="utf-8").write("<svg><text>now gpu-validated (strict, sm_61) in v2.0.0.</text></svg>\n")
        open(p_svg_extra, "w", encoding="utf-8").write("<svg><text>now gpu-validated (strict, sm_61, sm_80 &amp; sm_120) in v2.0.0.</text></svg>\n")
        open(p_svg_ok, "w", encoding="utf-8").write("<svg><text>now gpu-validated (strict, sm_61 &amp; sm_120) in v2.0.0.</text></svg>\n")
        open(p_rv2_stale, "w", encoding="utf-8").write('"""sm_120 stays [U] until its one-shot slot receipt is ingested."""\n')
        open(p_rm_unq, "w", encoding="utf-8").write("40fe94f 26d7b52 RTX 5090 (`sm_120`) measurements come from development run 82e536b.\n")
        open(p_rm_noscope, "w", encoding="utf-8").write("40fe94f 26d7b52 no dev commit listed.\n")
        for nm, want, kw in (
            ("scope_svg_sm61_only", 1, {"files": [p_svg_stale], "readme_path": "", "render_v2_path": ""}),
            ("scope_svg_extra_sm80", 1, {"files": [p_svg_extra], "readme_path": "", "render_v2_path": ""}),
            ("scope_svg_both_ok", 0, {"files": [p_svg_ok], "readme_path": "", "render_v2_path": ""}),
            ("scope_readme_unqualified_rtx", 1, {"files": [], "readme_path": p_rm_unq, "render_v2_path": ""}),
            ("scope_readme_deleted_82e536b", 1, {"files": [], "readme_path": p_rm_noscope, "render_v2_path": ""}),
            ("scope_render_v2_stale_header", 1, {"files": [], "readme_path": "", "render_v2_path": p_rv2_stale}),
            ("scope_render_v2_shipped_ok", 0, {"files": [], "readme_path": "", "render_v2_path": os.path.join(SITE_DIR, "scripts", "render_v2_charts.py")}),
        ):
            errs = []
            check_release_arch_and_scope(errs, validated_archs=["61", "120"], **kw)
            if (1 if errs else 0) != want:
                bad.append((nm, errs))
            f2_probes.append((nm, want, ""))
        # Missing rasterizer fail-closed probes for generate_charts.py and check_docs.py itself
        td_norast = os.path.join(td, "no_magick")
        no_magick_env = dict(os.environ, PATH="/nonexistent_swg_path")
        r_nr = subprocess.run(
            [sys.executable, "-I", "-B", os.path.join(SITE_DIR, "scripts", "generate_charts.py"),
             "--data", DATA_PATH, "--out-dir", td_norast, "--only", "speedup_single_run"],
            env=no_magick_env, capture_output=True, text=True, check=False, timeout=60,
        )
        if r_nr.returncode == 0 or "magick" not in (r_nr.stderr + r_nr.stdout).lower():
            bad.append(("charts_missing_rasterizer", f"rc={r_nr.returncode} out={(r_nr.stderr + r_nr.stdout).strip()[:200]}"))
        f2_probes.append(("charts_missing_rasterizer", 1, ""))
        r_nr_cd = subprocess.run(
            [sys.executable, "-I", "-B", os.path.abspath(__file__)],
            env=no_magick_env, capture_output=True, text=True, check=False, timeout=60,
        )
        if r_nr_cd.returncode == 0 or "magick" not in (r_nr_cd.stderr + r_nr_cd.stdout).lower():
            bad.append(("check_docs_missing_magick", f"rc={r_nr_cd.returncode} out={(r_nr_cd.stderr + r_nr_cd.stdout).strip()[:200]}"))
        f2_probes.append(("check_docs_missing_magick", 1, ""))
        # Fast direct chart-pair tamper probes (text SVG edit, tEXt chunk, missing SVG)
        if os.path.isdir(CHARTS_DIR) and os.path.isfile(os.path.join(CHARTS_DIR, "speedup_single_run.png")):
            td_cp = os.path.join(td, "cp_comm")
            td_fr = os.path.join(td, "cp_fresh")
            os.makedirs(td_cp)
            os.makedirs(td_fr)
            for fn in ("speedup_single_run.svg", "speedup_single_run.png"):
                shutil.copy2(os.path.join(CHARTS_DIR, fn), os.path.join(td_cp, fn))
                shutil.copy2(os.path.join(CHARTS_DIR, fn), os.path.join(td_fr, fn))
            errs_ok = []
            _compare_chart_pair("speedup_single_run", td_cp, td_fr, R.verify_png_integrity, errs_ok)
            if errs_ok:
                bad.append(("chart_pair_ok", errs_ok))
            f2_probes.append(("chart_pair_ok", 0, ""))
            # Mutate SVG text
            p_cs = os.path.join(td_cp, "speedup_single_run.svg")
            orig_cs = open(p_cs, encoding="utf-8").read()
            open(p_cs, "w", encoding="utf-8").write(orig_cs.replace("strict, sm_61 &amp; sm_120", "strict, sm_61"))
            errs_ms = []
            _compare_chart_pair("speedup_single_run", td_cp, td_fr, R.verify_png_integrity, errs_ms)
            if not errs_ms:
                bad.append(("chart_pair_stale_svg", "not detected"))
            f2_probes.append(("chart_pair_stale_svg", 1, ""))
            open(p_cs, "w", encoding="utf-8").write(orig_cs)
            # Inject tEXt chunk into PNG
            p_cp = os.path.join(td_cp, "speedup_single_run.png")
            orig_cp = open(p_cp, "rb").read()
            txt_chunk = R._png_chunk(b"tEXt", b"Comment\x00stale")
            open(p_cp, "wb").write(orig_cp[:-12] + txt_chunk + orig_cp[-12:])
            errs_tx = []
            _compare_chart_pair("speedup_single_run", td_cp, td_fr, R.verify_png_integrity, errs_tx)
            if not errs_tx:
                bad.append(("chart_pair_png_text_chunk", "not detected"))
            f2_probes.append(("chart_pair_png_text_chunk", 1, ""))
            open(p_cp, "wb").write(orig_cp)
            # Delete SVG
            os.remove(p_cs)
            errs_ds = []
            _compare_chart_pair("speedup_single_run", td_cp, td_fr, R.verify_png_integrity, errs_ds)
            if not errs_ds:
                bad.append(("chart_pair_missing_svg", "not detected"))
            f2_probes.append(("chart_pair_missing_svg", 1, ""))
    cases = cases + ref_cases + um_cases + gh_cases + arch_cases + real_arch + f2_probes
    print(f"[check_docs --selftest] {'PASS' if not bad else 'FAIL'} ({len(cases) - len(bad)}/{len(cases)} probes)"
          + ("" if not bad else f" failed: {bad}"))
    return 0 if not bad else 1


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if "--selftest" in argv:
        if len(argv) != 1:
            print("usage: check_docs.py [--root DIR] [--ci-svg-only] | --selftest", file=sys.stderr)
            return 2
        return selftest()
    ci_svg_only = False
    root_dir = None
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == "--ci-svg-only" and not ci_svg_only:
            ci_svg_only = True
            i += 1
        elif arg == "--root" and root_dir is None and i + 1 < len(argv) and not argv[i + 1].startswith("-"):
            root_dir = argv[i + 1]
            i += 2
        else:
            print("usage: check_docs.py [--root DIR] [--ci-svg-only] | --selftest", file=sys.stderr)
            return 2
    if root_dir is not None:
        if not os.path.isdir(root_dir):
            print(f"[check_docs] --root {root_dir!r} is not a directory", file=sys.stderr)
            return 2
        _bind_root(root_dir)
    errs = []
    check_benchmarks(errs)
    check_charts(errs, ci_svg_only=ci_svg_only)
    check_hero_and_v2(errs)
    nav_files = check_mkdocs_nav(errs)
    check_links(errs)
    check_llms_and_license(nav_files, errs)
    check_public_doc_hygiene(errs)
    check_internal_refs(errs)
    check_stale_claims(errs)
    check_summary_archs(errs)
    check_admit_examples(errs)
    check_release_arch_and_scope(errs)
    if errs:
        for e in errs:
            print(f"FAIL: {e}", file=sys.stderr)
        print(f"[check_docs] FAIL ({len(errs)} error(s))", file=sys.stderr)
        return 1
    mode_tag = "SVGs scratch-exact + PNG integrity (ci-svg-only)" if ci_svg_only else "SVGs+PNGs match fresh scratch renders"
    print(f"[check_docs] PASS (benchmarks + hero_vram valid, {len(EXPECTED_CHARTS)}+{len(V2_CHARTS)} {mode_tag}, "
          f"v2.0.0 accounting, {len(nav_files)} nav pages, 0 broken links, GPL-3.0-or-later + TU Delft NOTICE verified, 0 leaks)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
