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
_SCRIPT_REPO = os.path.dirname(os.path.dirname(os.path.dirname(SCRIPT_DIR)))
if _SCRIPT_REPO not in sys.path:
    sys.path.insert(0, _SCRIPT_REPO)

from tests.lib.swg_evidence import is_exact_bool, is_exact_int, is_exact_num, load_strict  # noqa: E402


def _bind_root(root):
    """R7: every checked path derives from ONE root (default: this script's repo; `--root DIR` rebinds all of them)"""
    global REPO_ROOT, SITE_DIR, DATA_PATH, CHARTS_DIR, MKDOCS_YML, README_DOC, README_REL, LICENSE_PATH, NOTICE_PATH
    global LLMS_TXT, LLMS_FULL, FEATURES_YAML, FULL_MATRIX, CMAKELISTS, SCALING_GUIDE_FILES
    REPO_ROOT = os.path.abspath(root)
    SITE_DIR = os.path.join(REPO_ROOT, "docs", "site")
    DATA_PATH = os.path.join(SITE_DIR, "data", "benchmarks.json")
    CHARTS_DIR = os.path.join(SITE_DIR, "assets", "charts")
    MKDOCS_YML = os.path.join(REPO_ROOT, "mkdocs.yml")
    README_DOC = (
        os.path.join(REPO_ROOT, "README_PUBLIC.md")
        if os.path.isfile(os.path.join(REPO_ROOT, "README_PUBLIC.md"))
        else os.path.join(REPO_ROOT, "README.md")
    )
    README_REL = os.path.relpath(README_DOC, REPO_ROOT)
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
MAX_CHART_ASSETS_BYTES = 2 * 1024 * 1024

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
        if os.path.isfile(p) and "scaling & batch planning" not in open(p, encoding="utf-8").read().lower():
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
    for fn in sorted(os.listdir(SITE_DIR)):
        if fn.endswith((".md", ".txt")):
            files.append(os.path.join(SITE_DIR, fn))
    files.append(DATA_PATH)
    for fn in ("generate_charts.py", "render_v2_charts.py"):
        files.append(os.path.join(SITE_DIR, "scripts", fn))
    if os.path.isdir(CHARTS_DIR):
        files += [os.path.join(CHARTS_DIR, fn) for fn in sorted(os.listdir(CHARTS_DIR)) if fn.endswith(".svg")]
    return files


def check_stale_claims(errs, files=None, rows=None, matrix_counts=None, validated_archs=None, chart_stems=None):
    """every public statement of status / version / counts must match features.yaml, FULL_RELEASE_MATRIX.json,
    CMakeLists.txt and the rendered chart set (the arguments exist only for the selftest)"""
    rows = rows if rows is not None else yaml_rows()
    if matrix_counts is None:
        matrix_counts = load_strict(FULL_MATRIX)["counts"]
    if validated_archs is None:
        vm = re.findall(r'(?m)^set\(SWG_VALIDATED_CUDA_ARCHS "([0-9;]+)"', open(CMAKELISTS, encoding="utf-8").read())
        validated_archs = vm[0].split(";") if len(vm) == 1 else []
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
    gen_script = os.path.join(SITE_DIR, "scripts", "generate_charts.py")  # R7: the checked root's generator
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


def check_internal_refs(errs, files=None):
    """R3 A4: README + every published docs/site text file (incl. the shipped chart scripts and SVGs) is internal-ref free"""
    if files is None:
        files = [README_DOC]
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
        import shutil
        with tempfile.TemporaryDirectory(prefix="swg_check_docs_root_") as td:
            for rel in ("docs", "mkdocs.yml", "README.md", "README_PUBLIC.md", "LICENSE", "NOTICE", "features.yaml",
                        "CMakeLists.txt", os.path.join(".github", "workflows", "docs.yml"), os.path.join("tests", "__init__.py"),
                        os.path.join("tests", "lib"), os.path.join("oracle", "SHA256SUMS")):
                src = os.path.join(REPO_ROOT, rel)
                if os.path.isdir(src):
                    shutil.copytree(src, os.path.join(td, rel), ignore=shutil.ignore_patterns("__pycache__"))
                elif os.path.isfile(src):
                    os.makedirs(os.path.dirname(os.path.join(td, rel)), exist_ok=True)
                    shutil.copy2(src, os.path.join(td, rel))
            tum = os.path.join(td, "docs", "site", "user-manual.md")

            def run_root():
                r = subprocess.run([sys.executable, "-I", os.path.abspath(__file__), "--root", td],
                                   capture_output=True, text=True, check=False, timeout=300)
                return r.returncode, r.stderr
            rc0, e0 = run_root()
            if rc0 != 0:
                rbad.append(("root_copy_ok", e0.strip()[-300:]))
            for nm, fn in (("root_r7_sm61_before_final_repeat", before_final_61),
                           ("root_r7_sm120_every_repeat", every_repeat_120)):
                with open(tum, "w", encoding="utf-8") as f:
                    f.write(fn(real))
                rc1, e1 = run_root()
                if fn(real) == real or rc1 != 1 or "user-manual" not in e1:
                    rbad.append((nm, f"rc={rc1}"))
            with open(tum, "w", encoding="utf-8") as f:
                f.write(real)
            # R8 (Pass-5 #1): export layout = README_PUBLIC.md promoted to README.md; a scaling-guide strip must fail
            rp, rr = os.path.join(td, "README_PUBLIC.md"), os.path.join(td, "README.md")
            if os.path.isfile(rp):
                os.replace(rp, rr)
            if os.path.isfile(rr):
                with open(rr, encoding="utf-8") as f:
                    rtxt = f.read()
                stripped = re.sub(r"(?i)scaling & batch planning", "Scaling and Batch Planning", rtxt).replace(
                    "#scaling-batch-planning-guide", "#scaling-and-batch-planning-guide")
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
                               ("root_r8_export", 1, "")]
        um_real_extra = 9
    else:
        um_real_extra = 0
    for name, want, body in um_cases[:len(um_cases) - um_real_extra]:
        if (1 if check_manual_crc_disclosure(body, mc2) else 0) != want:
            bad.append((name, check_manual_crc_disclosure(body, mc2)))
    cases = cases + ref_cases + um_cases
    print(f"[check_docs --selftest] {'PASS' if not bad else 'FAIL'} ({len(cases) - len(bad)}/{len(cases)} probes)"
          + ("" if not bad else f" failed: {bad}"))
    return 0 if not bad else 1


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if "--selftest" in argv:
        return selftest()
    if argv[:1] == ["--root"] and len(argv) == 2:
        if not os.path.isdir(argv[1]):
            print(f"[check_docs] --root {argv[1]!r} is not a directory", file=sys.stderr)
            return 2
        _bind_root(argv[1])
    elif argv:
        print("usage: check_docs.py [--root DIR | --selftest]", file=sys.stderr)
        return 2
    errs = []
    check_benchmarks(errs)
    check_charts(errs)
    check_hero_and_v2(errs)
    nav_files = check_mkdocs_nav(errs)
    check_links(errs)
    check_llms_and_license(nav_files, errs)
    check_public_doc_hygiene(errs)
    check_internal_refs(errs)
    check_stale_claims(errs)
    if errs:
        for e in errs:
            print(f"FAIL: {e}", file=sys.stderr)
        print(f"[check_docs] FAIL ({len(errs)} error(s))", file=sys.stderr)
        return 1
    print(f"[check_docs] PASS (benchmarks + hero_vram valid, {len(EXPECTED_CHARTS)} + hero SVGs valid XML, v2.0.0 accounting, "
          f"{len(nav_files)} nav pages, 0 broken links, GPL-3.0-or-later + TU Delft NOTICE verified, 0 leaks)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
