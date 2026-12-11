#!/usr/bin/env python3
"""Pinned serial SWAN 41.51 frozen oracle verifier for lane stage2-qcm-gen4 (M-S2D).

Enforces strict manifest completeness (Pass-1 A2 fix):
  - Every required fixture case (m5_qcm_iqcm1, m5_qcm_iqcm2, m5_qcm_gen4) is present.
  - Every entry in `bit_preserving_outputs` AND every case's full expected output set
    ({<case>.mat, <case>.tab, swg_final.hot}, 9 total) is present in `reference.outputs`
    with a strict 64-hex lowercase SHA-256 digest.
  - Re-runs each case twice under distinct MALLOC_PERTURB_ values (0, 170) against the
    pinned serial executable, verifies all 9/9 output digests and run-to-run bit identity,
    and runs off-controls (SCAT / GEN4 disabled) proving swg_final.hot changes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import subprocess
import sys

EXPECTED_OUTPUTS: dict[str, set[str]] = {
    "m5_qcm_iqcm1": {"m5_qcm_iqcm1.mat", "m5_qcm_iqcm1.tab", "swg_final.hot"},
    "m5_qcm_iqcm2": {"m5_qcm_iqcm2.mat", "m5_qcm_iqcm2.tab", "swg_final.hot"},
    "m5_qcm_gen4": {"m5_qcm_gen4.mat", "m5_qcm_gen4.tab", "swg_final.hot"},
}
EXPECTED_TOTAL_FILES = sum(len(v) for v in EXPECTED_OUTPUTS.values())
HEX_CHARS = set("0123456789abcdef")


def sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_sha256_hex(val: object) -> bool:
    return isinstance(val, str) and len(val) == 64 and all(ch in HEX_CHARS for ch in val)


def run_swan(oracle_bin: str, rdir: pathlib.Path, cpus: str, perturb: int) -> None:
    env = dict(os.environ)
    env["MALLOC_PERTURB_"] = str(perturb)
    res = subprocess.run(
        ["timeout", "120", "nice", "-n", "19", "taskset", "-c", cpus, oracle_bin],
        cwd=rdir,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    ptxt = (rdir / "PRINT").read_text(errors="replace") if (rdir / "PRINT").exists() else ""
    if res.returncode != 0 or not (rdir / "norm_end").exists():
        raise RuntimeError(f"{rdir.name}: SWAN oracle run failed (rc={res.returncode})")
    if "** Error" in ptxt or "Severe error" in ptxt:
        raise RuntimeError(f"{rdir.name}: SWAN error reported in PRINT")


def validate_manifest(cname: str, m: dict, exe_sha: str) -> dict[str, str]:
    ref = m.get("reference")
    if not isinstance(ref, dict):
        raise ValueError(f"{cname}: missing or invalid reference block in case.json")
    if ref.get("exe_sha256") != exe_sha:
        raise ValueError(f"{cname}: oracle exe_sha256 mismatch ({ref.get('exe_sha256')} != {exe_sha})")

    bpo = m.get("bit_preserving_outputs")
    if not isinstance(bpo, list) or not bpo or not all(isinstance(x, str) and x for x in bpo):
        raise ValueError(f"{cname}: bit_preserving_outputs must be a non-empty list of filenames")

    ref_outs = ref.get("outputs")
    if not isinstance(ref_outs, dict):
        raise ValueError(f"{cname}: missing reference.outputs mapping")

    missing_bpo = [fn for fn in bpo if fn not in ref_outs]
    if missing_bpo:
        raise ValueError(f"{cname}: reference.outputs missing required bit_preserving_outputs: {missing_bpo}")

    expected = EXPECTED_OUTPUTS[cname]
    missing_exp = sorted(expected - set(ref_outs.keys()))
    extra_exp = sorted(set(ref_outs.keys()) - expected)
    if missing_exp or extra_exp:
        raise ValueError(
            f"{cname}: reference.outputs keys mismatch (missing={missing_exp}, extra={extra_exp})"
        )

    for fname, want_sha in sorted(ref_outs.items()):
        if not is_sha256_hex(want_sha):
            raise ValueError(f"{cname}/{fname}: invalid sha256 digest in reference.outputs: {want_sha!r}")

    return ref_outs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True, help="Repository root containing tests/lib/swg_evidence.py")
    ap.add_argument("--cases-dir", required=True, help="Directory holding m5_qcm_* case subdirectories")
    ap.add_argument("--oracle", required=True, help="Path to pinned serial SWAN 41.51 executable")
    ap.add_argument("--work-dir", required=True, help="Scratch directory for oracle runs")
    ap.add_argument("--cpus", required=True, help="CPU affinity list for taskset")
    ap.add_argument("--json", required=True, help="Output JSON report path")
    args = ap.parse_args()

    root = pathlib.Path(args.root)
    cases_dir = pathlib.Path(args.cases_dir)
    oracle_bin = args.oracle
    work_dir = pathlib.Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    json_out = pathlib.Path(args.json)

    sys.path.insert(0, str(root / "tests/lib"))
    import swg_evidence  # noqa: E402

    exe_sha = sha256(pathlib.Path(oracle_bin))
    cases = ["m5_qcm_iqcm1", "m5_qcm_iqcm2", "m5_qcm_gen4"]

    # Validate ALL manifests completely before running SWAN (fails fast on omitted hashes).
    loaded: list[tuple[str, pathlib.Path, dict, dict[str, str]]] = []
    for cname in cases:
        cdir = cases_dir / cname
        m = swg_evidence.load_strict(cdir / "case.json")
        ref_outs = validate_manifest(cname, m, exe_sha)
        deck = cdir / m["deck"]
        if sha256(deck) != m["deck_sha256"]:
            raise ValueError(f"{cname}: deck sha256 mismatch")
        for ent in m["inputs"]:
            ip = cdir / ent["name"]
            if not ip.exists():
                ip = root / ent["src"]
            if sha256(ip) != ent["sha256"]:
                raise ValueError(f"{cname}: input {ent['name']} sha256 mismatch")
        loaded.append((cname, cdir, m, ref_outs))

    results = []
    total_files = 0
    for cname, cdir, m, ref_outs in loaded:
        deck = cdir / m["deck"]
        hot_hashes: list[str] = []
        for tag, perturb in (("r0", 0), ("r1", 170)):
            rdir = work_dir / f"{cname}_{tag}"
            rdir.mkdir(parents=True, exist_ok=True)
            (rdir / "INPUT").write_bytes(deck.read_bytes())
            for ent in m["inputs"]:
                ip = cdir / ent["name"]
                if not ip.exists():
                    ip = root / ent["src"]
                (rdir / ent["name"]).write_bytes(ip.read_bytes())
            run_swan(oracle_bin, rdir, args.cpus, perturb)
            for fname in sorted(EXPECTED_OUTPUTS[cname]):
                want_sha = ref_outs[fname]
                out_file = rdir / fname
                if not out_file.is_file():
                    raise RuntimeError(f"{cname}/{fname} ({tag}): required output file missing")
                got_sha = sha256(out_file)
                if got_sha != want_sha:
                    raise RuntimeError(f"{cname}/{fname} ({tag}): sha256 mismatch ({got_sha} != {want_sha})")
                if tag == "r0":
                    total_files += 1
            hot_hashes.append(sha256(rdir / "swg_final.hot"))
        if hot_hashes[0] != hot_hashes[1]:
            raise RuntimeError(f"{cname}: non-deterministic swg_final.hot across MALLOC_PERTURB_")

        # Branch sensitivity control: disable QCM / GEN4 and verify swg_final.hot changes
        ctrl = work_dir / f"{cname}_ctrl"
        ctrl.mkdir(parents=True, exist_ok=True)
        for ent in m["inputs"]:
            ip = cdir / ent["name"]
            if not ip.exists():
                ip = root / ent["src"]
            (ctrl / ent["name"]).write_bytes(ip.read_bytes())
        lines = deck.read_text(encoding="ascii").splitlines()
        if cname == "m5_qcm_gen4":
            ctrl_lines: list[str] = []
            for ln in lines:
                if ln.strip() == "GEN4":
                    ctrl_lines.extend(["OFF QUAD", "OFF WCAP"])
                else:
                    ctrl_lines.append(ln)
        else:
            ctrl_lines = [ln for ln in lines if not ln.strip().startswith("SCAT ")]
        (ctrl / "INPUT").write_text("\n".join(ctrl_lines) + "\n", encoding="ascii")
        run_swan(oracle_bin, ctrl, args.cpus, 0)
        ctrl_hot = sha256(ctrl / "swg_final.hot")
        if ctrl_hot == hot_hashes[0]:
            raise RuntimeError(f"{cname}: off-control produced identical swg_final.hot!")

        results.append({
            "case": cname,
            "outputs_matched": len(EXPECTED_OUTPUTS[cname]),
            "deterministic_2x": True,
            "branch_control_changed": True,
            "hot_sha256": hot_hashes[0],
            "ctrl_hot_sha256": ctrl_hot,
        })
        print(
            f"  [PASS] {cname}: {len(EXPECTED_OUTPUTS[cname])}/{len(EXPECTED_OUTPUTS[cname])} sha256 MATCH, "
            f"2x MALLOC_PERTURB_ det, branch control changed ({hot_hashes[0][:10]} != {ctrl_hot[:10]})"
        )

    if total_files != EXPECTED_TOTAL_FILES:
        raise RuntimeError(f"Expected {EXPECTED_TOTAL_FILES} verified output hashes, got {total_files}")

    json_out.write_text(
        json.dumps(
            {
                "oracle_exe_sha256": exe_sha,
                "cases_passed": len(results),
                "files_matched": total_files,
                "files_expected": EXPECTED_TOTAL_FILES,
                "cases": results,
                "verdict": "PASS",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"[FAIL] verify_oracle: {exc}", file=sys.stderr)
        raise SystemExit(1)
