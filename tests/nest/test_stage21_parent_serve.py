#!/usr/bin/env python3
"""Comprehensive Stage-21 500 m Parent SPECOUT gate for swg-serve (lane stage21-parent-serve, #75).

Proves operational's 500 m Tenerife parent (canairy_real_pkg/2_p4_nesting_12x/parents/h01..h12) runs in ONE
batched swg-serve call (`heterogeneous_wlev: true`, `max_tile: "auto"`, `format: "inpgrid"` directly from
wind.dat, `specout` ABS) producing BOTH:
  - `parent.mat`    : 0 IEEE-754 bit diffs across all 12 hours vs pinned pristine serial SWAN 41.51 (bbd80445)
  - `takeoffs.spec` : 0 BYTE diffs across all 12 hours (~3.67 MB exact ASCII) vs pinned serial SWAN (bbd80445)
with `device_allocs == 0` during `run_stage21`, plus REL frequency mode, inline `xy`, `specout_indices`,
`specout_out`-only, mixed hours, `streams: 2`, `prep_threads: 1 & 4`, CPU parity, CPU TSan (`0` warnings),
and ALL fail-closed negative / atomic Phase-3b EIO / fault-injection tests.

Subcommands:
  stage   (CPU) verify 813/813 custody before & after, run pinned serial bbd80445 on h01..h12 (ABS) + h01/h03
          (REL), capture 1 base capsule of h01 with current swangpu_val, convert wind.dat -> inpgrid F32,
          prepare union takeoffs.loc + per-hour takeoffs.loc + canonical mutated negative capsules.
  run-gpu (GPU lock) run full CUDA suite (graph/warp 12h, levels/warp 12h, 12x CLI timing, prod smoke,
          modes B1-B7, fail-closed negatives C1-C12 incl. renameat EIO & swg-serve_fault OOM).
  run-cpu (CPU) run full 12h CPU backend proof + modes + negatives, OR `--tsan` against CPU TSan build.
"""
import argparse
import hashlib
import json
import os
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import time
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gate_stage21_batch as g  # noqa: E402
import parent_stage21_proof as pp  # noqa: E402


def is_strict_int(v):
    return type(v) is int


def pad8(n):
    return (8 - (n % 8)) % 8


def rewrite_capsule(src_path, dst_path, drop_names=(), replace_i32=None):
    """Parse SWGCAPS1 capsule and write a canonical valid capsule with records dropped or i32 scalars replaced."""
    replace_i32 = dict(replace_i32 or {})
    drop_set = set(drop_names)
    with open(src_path, "rb") as f:
        data = f.read()
    if len(data) < 32 or data[:8] != b"SWGCAPS1":
        raise RuntimeError(f"not a SWGCAPS1 capsule: {src_path}")
    ver, bo = struct.unpack_from("<II", data, 8)
    if ver != 1 or bo != 0x01020304:
        raise RuntimeError(f"unsupported capsule header ver={ver} bo={bo:#x}")

    out = bytearray(data[:16])
    crcs = []
    pos = 16
    end_pos = len(data) - 16
    while pos < end_pos:
        magic = struct.unpack_from("<I", data, pos)[0]
        if magic != 0x43455253:
            raise RuntimeError(f"bad record magic {magic:#x} at {pos}")
        klass, dtype, rank = struct.unpack_from("<III", data, pos + 4)
        count, pbytes = struct.unpack_from("<QQ", data, pos + 80)
        flags, nlen, ulen, _rsv, sent = struct.unpack_from("<IIIIq", data, pos + 96)
        hdr_fixed = 120
        name = data[pos + hdr_fixed:pos + hdr_fixed + nlen].decode("ascii")
        name_unit_pad = pad8(nlen + ulen)
        hdr_len = hdr_fixed + nlen + ulen + name_unit_pad
        pay_pad = pad8(pbytes)
        rec_body_len = hdr_len + pbytes + pay_pad
        rec_total = rec_body_len + 8
        rec_hdr = bytearray(data[pos:pos + hdr_len])
        payload = bytearray(data[pos + hdr_len:pos + hdr_len + pbytes])
        pos += rec_total
        if name in drop_set:
            continue
        if name in replace_i32:
            if pbytes != 4:
                raise RuntimeError(f"replace_i32 target {name!r} has pbytes={pbytes}")
            payload = bytearray(struct.pack("<i", int(replace_i32[name])))
        body = bytes(rec_hdr) + bytes(payload) + (b"\x00" * pay_pad)
        rcrc = zlib.crc32(body) & 0xFFFFFFFF
        out.extend(body)
        out.extend(struct.pack("<II", rcrc, 0))
        crcs.append(rcrc)
    if data[end_pos:end_pos + 8] != b"SWGCEND1":
        raise RuntimeError("missing SWGCEND1 trailer")
    all_crc_bytes = b"".join(struct.pack("<I", c) for c in crcs)
    end_crc = zlib.crc32(all_crc_bytes) & 0xFFFFFFFF
    out.extend(b"SWGCEND1")
    out.extend(struct.pack("<II", len(crcs), end_crc))
    pp._atomic_write_bytes_excl(dst_path, bytes(out))


def make_rel_deck(deck_txt):
    """Switch SPECOUT 'history' SPEC2D ABS -> REL for REL frequency oracle verification."""
    old = "SPECOUT 'history' SPEC2D ABS 'takeoffs.spec'"
    new = "SPECOUT 'history' SPEC2D REL 'takeoffs.spec'"
    if old not in deck_txt:
        raise RuntimeError("expected SPECOUT ABS line in parent deck")
    return deck_txt.replace(old, new, 1)


def stage_cmd(a):
    _, cpus = g.env_cpus()
    work = os.path.abspath(a.work)
    build = os.path.abspath(a.build)
    serial = os.path.abspath(a.serial_exe)
    val = os.path.join(build, "val", "host", "swangpu")
    if os.path.islink(val) or not os.path.isfile(val):
        g.die(f"missing swangpu_val: {val}")
    if os.path.islink(serial) or not os.path.isfile(serial):
        g.die(f"missing serial oracle: {serial}")
    got_serial_sha = g.ev.sha256_file(serial)
    want_serial_sha = g.pinned_sha()
    if got_serial_sha != want_serial_sha:
        g.die(f"serial oracle SHA mismatch: {got_serial_sha} != {want_serial_sha}")
    val_sha = g.ev.sha256_file(val)

    pkg_root, pdir, hours, custody_before = pp.pkg_parents(None, None)
    pkg_sums_sha = custody_before["sha256sums_sha256"]
    shared = os.path.join(pdir, "shared_parent")
    pp.assert_disjoint_roots(work, pkg_root)
    pp.assert_disjoint_roots(work, build)
    if _is_same_or_inside(work, serial) or _is_same_or_inside(serial, work):
        raise pp.CustodyError(f"work directory '{work}' overlaps serial oracle '{serial}'")
    pp._assert_no_symlink_ancestors_to_root(work)
    os.makedirs(work, exist_ok=True)
    for sub in ("ser", "ser_rel", "caps", "winds", "spcs", "locs", "neg", "out_gpu", "out_cpu", "out_tsan", "tmp"):
        pp._safe_makedirs(work, os.path.join(work, sub))

    try:
        ser_jobs = []
        cap_jobs = []
        newly_ser = {}
        newly_rel = {}
        meta = []
        base_cap = os.path.join(work, "caps", "parent_base.0001.swgc")
        proj_pair = None
        cap_tmp_dir = None

        for i, h in enumerate(hours):
            src = os.path.join(pdir, h)
            deck = open(os.path.join(src, "INPUT"), "r", encoding="ascii").read()
            pp.validate_parent_deck(deck)
            pj = pp.parse_proj_from_deck(deck)
            if proj_pair is None:
                proj_pair = pj
            elif pj != proj_pair:
                raise pp.CustodyError(f"{h}: PROJ {pj!r} != {proj_pair!r}")

            # Copy edges, takeoffs.loc, and convert wind.dat directly to inpgrid F32 (zero wind captures!)
            spc_dir = os.path.join(work, "spcs", h)
            pp._safe_makedirs(work, spc_dir)
            spcs = []
            for ed in pp.EDGES:
                dp = os.path.join(spc_dir, f"edge-{ed}.spec")
                pp._copy_regular_file(os.path.join(src, f"edge-{ed}.spec"), dp, dst_root=work)
                _, crc = g.crc32_file(dp)
                spcs.append({"path": dp, "crc32": crc})

            loc_dst = os.path.join(work, "locs", f"{h}_takeoffs.loc")
            pp._copy_regular_file(os.path.join(src, "takeoffs.loc"), loc_dst, dst_root=work)

            w_raw = pp.parse_wind_dat_to_inpgrid_f32(os.path.join(src, "wind.dat"))
            w_dst = os.path.join(work, "winds", f"{h}_inpgrid.f32")
            pp._atomic_write_bytes_excl(w_dst, w_raw, root_dir=work)
            wb, wc = g.crc32_file(w_dst)

            # Serial ABS reference (parent.mat + takeoffs.spec; require_spec=True forbids legacy MAT-only seals!)
            rd = os.path.join(work, "ser", h)
            inp_fp = pp.hour_input_fingerprint(src, shared, deck, got_serial_sha, pkg_sums_sha)
            if not pp.parent_mat_cache_valid(rd, inp_fp, got_serial_sha, pkg_sums_sha, kit_root=work,
                                             require_spec=True):
                pp.prep(src, rd, deck, shared, scratch_root=work)
                ser_jobs.append((f"ser_{h}", [serial], rd, {}))
                newly_ser[h] = (rd, inp_fp)

            # Serial REL reference on h01 (53 pts) and h03 (54 pts; require_spec=True!)
            if i in (0, 2):
                deck_rel = make_rel_deck(deck)
                rd_rel = os.path.join(work, "ser_rel", h)
                rel_fp = pp.hour_input_fingerprint(src, shared, deck_rel, got_serial_sha, pkg_sums_sha)
                if not pp.parent_mat_cache_valid(rd_rel, rel_fp, got_serial_sha, pkg_sums_sha, kit_root=work,
                                                 require_spec=True):
                    pp.prep(src, rd_rel, deck, shared, scratch_root=work)
                    pp._atomic_write_text(work, os.path.join(rd_rel, "INPUT"), deck_rel, encoding="ascii")
                    ser_jobs.append((f"ser_rel_{h}", [serial], rd_rel, {}))
                    newly_rel[h] = (rd_rel, rel_fp)

            # Base capsule of h01 with current swangpu_val
            if i == 0:
                base_fp = pp.hour_input_fingerprint(src, shared, deck, val_sha, pkg_sums_sha)
                base_opts = pp._base_cap_opts(h)
                if pp.derived_cache_valid(work, base_cap, "base_capsule", base_fp, val_sha, pkg_sums_sha,
                                          base_opts) is None:
                    cd = os.path.join(work, "tmp", "cap_base")
                    pp.prep(src, cd, deck, shared, scratch_root=work)
                    cap_tmp_dir = tempfile.mkdtemp(prefix=".cap_", dir=os.path.join(work, "caps"))
                    cap_jobs.append(("cap_base", [val], cd, {
                        "SWG_ADMIT": "implemented", "SWG_BACKEND": "cpu", "SWG_CAPSULE_MAX": "1",
                        "SWG_CAPSULE": os.path.join(cap_tmp_dir, "parent_base"),
                    }))
                    newly_base = (base_fp, base_opts, os.path.join(cap_tmp_dir, "parent_base.0001.swgc"))
                else:
                    newly_base = None

            meta.append({
                "hour": h,
                "wlev_text": pp.set_level(deck),
                "src": src,
                "loc_path": loc_dst,
                "wind_inpgrid": {"format": "inpgrid", "path": w_dst, "bytes": wb, "crc32": wc},
                "spcs": spcs,
                "ref_mat": os.path.join(rd, "parent.mat"),
                "ref_spec": os.path.join(rd, "takeoffs.spec"),
            })

        union_txt = pp.build_union_takeoffs_loc([m["src"] for m in meta])
        union_loc = os.path.join(work, "locs", "union_takeoffs.loc")
        pp._atomic_write_text(work, union_loc, union_txt, encoding="ascii")
        union_lines = [ln.strip() for ln in union_txt.splitlines() if ln.strip()]
        union_xy = [[float(ln.split()[0]), float(ln.split()[1])] for ln in union_lines]

        for nm, jobs in (("capture", cap_jobs), ("serial", ser_jobs)):
            if jobs:
                print(f"[stage] {len(jobs)} {nm} jobs on CPUs {cpus}", flush=True)
                for jn, (rc, wall, log_p) in g.run_parallel_cpu(jobs, cpus, timeout_s=1800).items():
                    if rc != 0:
                        g.die(f"{jn} failed rc={rc}: {open(log_p, errors='replace').read()[-600:]}")
                    print(f"[stage] {jn} rc=0 {wall:.1f}s", flush=True)

        if newly_base is not None:
            bfp, bopts, tmp_c = newly_base
            os.chmod(tmp_c, 0o644)
            os.replace(tmp_c, base_cap)
            pp.write_derived_custody(work, base_cap, "base_capsule", bfp, val_sha, pkg_sums_sha, bopts)
        if cap_tmp_dir and os.path.exists(cap_tmp_dir):
            pp._safe_rmtree(work, cap_tmp_dir)
        if os.path.exists(os.path.join(work, "tmp", "cap_base")):
            pp._safe_rmtree(work, os.path.join(work, "tmp", "cap_base"))

        for h, (rd, fp) in newly_ser.items():
            sp_ref = os.path.join(rd, "takeoffs.spec")
            pp.assert_confined_no_symlinks(work, sp_ref, must_exist=True)
            if not os.path.isfile(sp_ref):
                g.die(f"serial ABS {h} did not produce regular takeoffs.spec")
            pp.write_parent_mat_custody(work, rd, fp, got_serial_sha, pkg_sums_sha)
        for h, (rd, fp) in newly_rel.items():
            sp_ref = os.path.join(rd, "takeoffs.spec")
            pp.assert_confined_no_symlinks(work, sp_ref, must_exist=True)
            if not os.path.isfile(sp_ref):
                g.die(f"serial REL {h} did not produce regular takeoffs.spec")
            pp.write_parent_mat_custody(work, rd, fp, got_serial_sha, pkg_sums_sha)

        # Compute exact subset indices for h01 (53 pts) within union (54 pts)
        union_map = {(round(x, 10), round(y, 10)): idx for idx, (x, y) in enumerate(union_xy)}
        h0_lines = [ln.strip() for ln in open(meta[0]["loc_path"], "r", encoding="ascii") if ln.strip()]
        h0_indices = [union_map[(round(float(ln.split()[0]), 10), round(float(ln.split()[1]), 10))] for ln in h0_lines]

        kit_payload = {
            "pkg_root": pkg_root,
            "pkg_sums_sha256": pkg_sums_sha,
            "kit_realpath": os.path.realpath(work),
            "serial_sha256": got_serial_sha,
            "val_exe_sha256": val_sha,
            "base_capsule": base_cap,
            "base_capsule_sha256": g.ev.sha256_file(base_cap),
            "union_loc": union_loc,
            "union_loc_sha256": g.ev.sha256_file(union_loc),
            "union_xy": union_xy,
            "h0_indices": h0_indices,
            "projid": proj_pair[0],
            "projnr": proj_pair[1],
            "hours": meta,
            "rel_refs": {
                hours[0]: os.path.join(work, "ser_rel", hours[0], "takeoffs.spec"),
                hours[2]: os.path.join(work, "ser_rel", hours[2], "takeoffs.spec"),
            },
            "custody_files_checked": custody_before["files_checked"],
        }
        pp._atomic_write_text(work, os.path.join(work, "kit.json"), json.dumps(kit_payload, indent=1) + "\n")
    finally:
        cust_after = pp._check_post_custody(pkg_root, custody_before, pkg_sums_sha, "stage")
    print(f"[stage] PASS: {len(meta)} hours + 2 REL refs (custody {cust_after['files_ok']}/{cust_after['files_checked']} OK)",
          flush=True)


def make_hour_req(m, out_mat=None, out_spec=None, use_hour_loc=True, spec_indices=None, label=None, wind_override=None):
    obj = {
        "label": label if label is not None else m["hour"],
        "wlev": float(m["wlev_text"]),
        "wind": wind_override if wind_override is not None else m["wind_inpgrid"],
        "bnd": {"spc_paths": [x["path"] for x in m["spcs"]], "crc32s": [x["crc32"] for x in m["spcs"]]},
    }
    if out_mat is not None:
        obj["output"] = out_mat
    if out_spec is not None:
        obj["specout_out"] = out_spec
    if spec_indices is not None:
        obj["specout_indices"] = spec_indices
    elif out_spec is not None and use_hour_loc:
        obj["specout_points_file"] = m["loc_path"]
    return obj


def compare_12h(hours_meta, out_dir, prefix, include_xy=False):
    qty_cmp = ([("XP", "XP", "Xp"), ("YP", "YP", "Yp")] + list(pp.QTY)) if include_xy else pp.QTY
    mat_floats, mat_diffs = 0, 0
    spec_bytes, spec_diffs = 0, 0
    bad = []
    for m in hours_meta:
        h = m["hour"]
        mp = os.path.join(out_dir, f"{prefix}_{h}.mat")
        sp = os.path.join(out_dir, f"{prefix}_{h}.spec")
        c, mm, notes = g.mat_compare(mp, m["ref_mat"], qty_cmp)
        sb, rb, sd, sfirst = pp.compare_specout_bytes(sp, m["ref_spec"])
        mat_floats += c
        mat_diffs += mm
        spec_bytes += rb
        spec_diffs += sd
        if mm != 0 or c <= 0 or sd != 0 or sb != rb or sb <= 0 or notes:
            bad.append({"hour": h, "mat_diffs": mm, "mat_c": c, "spec_diffs": sd, "spec_first": sfirst,
                        "sb": sb, "rb": rb, "notes": notes[:3]})
    return {
        "mat_floats": mat_floats, "mat_bit_diffs": mat_diffs,
        "spec_bytes": spec_bytes, "spec_byte_diffs": spec_diffs,
        "ok": mat_floats > 0 and mat_diffs == 0 and spec_bytes > 0 and spec_diffs == 0 and not bad,
        "bad": bad[:4],
    }


def _is_same_or_inside(path_a, path_b):
    """Return True if path_a equals path_b or lies strictly inside path_b."""
    a = os.path.abspath(path_a)
    b = os.path.abspath(path_b)
    if a == b:
        return True
    try:
        return os.path.commonpath([a, b]) == b
    except ValueError:
        return False


def _enclosing_val_build_root(val_exe):
    """If val_exe is <build>/val/host/swangpu, return <build>; else return None."""
    v = os.path.abspath(val_exe)
    host_dir = os.path.dirname(v)
    val_dir = os.path.dirname(host_dir)
    if os.path.basename(host_dir) == "host" and os.path.basename(val_dir) == "val":
        cand = os.path.dirname(val_dir)
        if cand and cand != os.path.dirname(cand):
            return cand
    return None


def _validate_out_dest(out_json, pkg_root, work, build=None, protected_roots=(), protected_files=()):
    """A3: Validate --out destination strictly BEFORE checking kit or touching filesystem; NEVER pre-unlink.

    Rejects:
      - symlink ancestors / symlink leaf / existing directories (via pp._validate_external_dest_path)
      - --out inside or aliasing pkg_root, work, build, or any protected_roots (lexical & realpath, either direction)
      - --out equal to, ancestor/descendant of, or hardlink/inode-aliasing any protected_files (executables/inputs)
    """
    out_abs = pp._validate_external_dest_path(out_json, pkg_root=pkg_root, kit_root=work)
    out_real = os.path.realpath(out_abs)
    out_ino = None
    if os.path.lexists(out_abs):
        st = os.lstat(out_abs)
        out_ino = (st.st_dev, st.st_ino)

    roots = [work, pkg_root, build] + list(protected_roots)
    for r in roots:
        if not r:
            continue
        r_abs = os.path.abspath(r)
        r_real = os.path.realpath(r_abs)
        if _is_same_or_inside(out_abs, r_abs) or _is_same_or_inside(out_real, r_real):
            raise pp.CustodyError(f"output destination lies inside protected root '{r_abs}': '{out_abs}'")
        if _is_same_or_inside(r_abs, out_abs) or _is_same_or_inside(r_real, out_real):
            raise pp.CustodyError(f"output destination is an ancestor of protected root '{r_abs}': '{out_abs}'")

    for fp in protected_files:
        if not fp:
            continue
        f_abs = os.path.abspath(fp)
        f_real = os.path.realpath(f_abs)
        if _is_same_or_inside(out_abs, f_abs) or _is_same_or_inside(out_real, f_real):
            raise pp.CustodyError(f"output destination aliases protected path '{f_abs}': '{out_abs}'")
        if _is_same_or_inside(f_abs, out_abs) or _is_same_or_inside(f_real, out_real):
            raise pp.CustodyError(f"output destination is an ancestor of protected path '{f_abs}': '{out_abs}'")
        if out_ino is not None:
            for st_fn in (os.lstat, os.stat):
                try:
                    fst = st_fn(f_abs)
                except OSError:
                    continue
                if (fst.st_dev, fst.st_ino) == out_ino:
                    raise pp.CustodyError(f"output destination shares inode with protected file '{f_abs}': '{out_abs}'")
    return out_abs


def _require_executable(path, label):
    """A2: Fail-closed executable check (regular file, no symlink ancestors, executable bit set)."""
    ap = os.path.abspath(path)
    pp._assert_no_symlink_ancestors_to_root(ap)
    if os.path.islink(ap) or not os.path.isfile(ap) or not os.access(ap, os.X_OK):
        raise pp.CustodyError(f"missing required executable ({label}): {ap}")
    return ap


def _require_gpu_binaries(build):
    """A2: Require ALL 6 GPU gate binaries fail-closed (zero silent skips!)."""
    pp._assert_no_symlink_ancestors_to_root(build)
    if not os.path.isdir(build):
        raise pp.CustodyError(f"build directory missing: {build}")
    return {
        "serve_rel": _require_executable(os.path.join(build, "swg-serve"), "swg-serve"),
        "serve_prod": _require_executable(os.path.join(build, "swg-serve_prod"), "swg-serve_prod"),
        "serve_val": _require_executable(os.path.join(build, "swg-serve_val"), "swg-serve_val"),
        "serve_fault": _require_executable(os.path.join(build, "swg-serve_fault"), "swg-serve_fault"),
        "cli_exe": _require_executable(os.path.join(build, "host", "swangpu"), "host/swangpu"),
        "val_exe": _require_executable(os.path.join(build, "val", "host", "swangpu"), "val/host/swangpu"),
    }


def verify_and_reconstruct_kit(work, serial_exe, val_exe):
    """A1: Zero-trust kit verification & live reconstruction directly from pinned frozen package + pinned serial + live val_exe.

    Never trusts kit.json for inputs, WLEVs, executable digests, or oracle paths:
      - Verifies pinned production package (813/813 files, PINNED_PROD_SUMS_SHA256)
      - Verifies live serial_exe SHA-256 == pinned bbd80445...
      - Requires & hashes live capture executable val_exe on disk BEFORE kit reconstruction (both GPU & CPU/TSan!)
      - Verifies base capsule custody sidecar against live val_exe SHA-256 (rejects zeroed/recomputed sidecars!)
      - Reconstructs ALL 12 hours strictly from live manifest & live frozen INPUT/wind.dat/edge-*.spec/takeoffs.loc
      - Verifies every staged wind_inpgrid, takeoffs.loc, union_takeoffs.loc, and edge-*.spec byte-for-byte vs live pkg
      - Verifies every ABS (12h) and REL (h01, h03) serial oracle custody sidecar with require_spec=True
      - Cross-checks kit.json against reconstructed canonical records (catching any hour substitution or field tamper)
      - Verifies global inode uniqueness ((st_dev, st_ino)) & st_nlink == 1 & no-symlink confinement across ALL inputs/oracles
    """
    pp._assert_no_symlink_ancestors_to_root(work)
    if not os.path.isdir(work):
        raise pp.CustodyError(f"work directory missing: {work}")
    pkg_root, pdir, manifest_hours, custody_before = pp.pkg_parents(None, None)
    pkg_sums_sha = custody_before["sha256sums_sha256"]
    pp.assert_disjoint_roots(work, pkg_root)
    shared = os.path.join(pdir, "shared_parent")

    serial_abs = _require_executable(serial_exe, "serial oracle")
    serial_sha = g.ev.sha256_file(serial_abs)
    if serial_sha != g.pinned_sha():
        raise pp.CustodyError(f"serial oracle SHA-256 mismatch: {serial_sha} != {g.pinned_sha()}")

    if not val_exe:
        raise pp.CustodyError("missing required live capture executable (--val-exe)")
    val_abs = _require_executable(val_exe, "swangpu_val")
    live_val_sha = g.ev.sha256_file(val_abs)

    kit_json = os.path.join(work, "kit.json")
    pp.assert_confined_no_symlinks(work, kit_json, must_exist=True)
    if not os.path.isfile(kit_json) or os.lstat(kit_json).st_nlink != 1:
        raise pp.CustodyError(f"kit.json missing, non-regular, or hardlinked: {kit_json}")
    kit_raw = g.ev.load_strict(kit_json)
    if not isinstance(kit_raw, dict):
        raise pp.CustodyError("kit.json is not a JSON object")

    if kit_raw.get("pkg_root") != pkg_root:
        raise pp.CustodyError(f"kit.json pkg_root {kit_raw.get('pkg_root')!r} != live {pkg_root!r}")
    if kit_raw.get("pkg_sums_sha256") != pkg_sums_sha:
        raise pp.CustodyError("kit.json pkg_sums_sha256 mismatch vs live pinned package")
    if kit_raw.get("serial_sha256") != serial_sha:
        raise pp.CustodyError(f"kit.json serial_sha256 {kit_raw.get('serial_sha256')!r} != pinned {serial_sha!r}")
    if kit_raw.get("kit_realpath") is not None and kit_raw.get("kit_realpath") != os.path.realpath(work):
        raise pp.CustodyError("kit.json kit_realpath mismatch")

    val_sha = kit_raw.get("val_exe_sha256")
    if not isinstance(val_sha, str) or len(val_sha) != 64 or any(c not in "0123456789abcdef" for c in val_sha):
        raise pp.CustodyError("kit.json val_exe_sha256 missing or malformed")
    if live_val_sha != val_sha:
        raise pp.CustodyError(f"live swangpu_val SHA-256 {live_val_sha} != kit val_exe_sha256 {val_sha}")

    seen_inodes = {}

    def register_confined_reg(path, role_id):
        pp.assert_confined_no_symlinks(work, path, must_exist=True)
        st = os.lstat(path)
        if not stat.S_ISREG(st.st_mode):
            raise pp.CustodyError(f"{role_id}: non-regular file {path}")
        if st.st_nlink != 1:
            raise pp.CustodyError(f"{role_id}: hardlink alias detected (st_nlink={st.st_nlink} != 1): {path}")
        key = (st.st_dev, st.st_ino)
        if key in seen_inodes:
            raise pp.CustodyError(f"{role_id}: inode alias with {seen_inodes[key]}: {path}")
        seen_inodes[key] = role_id

    raw_hours = kit_raw.get("hours")
    if not isinstance(raw_hours, list) or len(raw_hours) != len(manifest_hours):
        raise pp.CustodyError(f"kit.json hours length mismatch ({len(raw_hours) if isinstance(raw_hours, list) else 'bad'} vs {len(manifest_hours)})")

    hours_meta = []
    rel_refs = {}
    proj_pair = None
    live_srcs = []
    base_cap = os.path.join(work, "caps", "parent_base.0001.swgc")
    register_confined_reg(base_cap, "base_capsule")

    for i, h in enumerate(manifest_hours):
        src = os.path.join(pdir, h)
        live_srcs.append(src)
        deck = open(os.path.join(src, "INPUT"), "r", encoding="ascii").read()
        pp.validate_parent_deck(deck)
        live_wlev = pp.set_level(deck)
        pj = pp.parse_proj_from_deck(deck)
        if proj_pair is None:
            proj_pair = pj
        elif pj != proj_pair:
            raise pp.CustodyError(f"{h}: live PROJ {pj!r} != {proj_pair!r}")

        if i == 0:
            base_fp = pp.hour_input_fingerprint(src, shared, deck, live_val_sha, pkg_sums_sha)
            base_rec = pp.derived_cache_valid(work, base_cap, "base_capsule", base_fp, live_val_sha, pkg_sums_sha,
                                              pp._base_cap_opts(h))
            if base_rec is None:
                raise pp.CustodyError("base_capsule custody sidecar missing or invalid")
            if kit_raw.get("base_capsule") != base_cap or kit_raw.get("base_capsule_sha256") != base_rec["artifact_sha256"]:
                raise pp.CustodyError("kit.json base_capsule path or SHA-256 mismatch")

        # Verify derived edges byte-for-byte vs live frozen package
        spcs = []
        for ed in pp.EDGES:
            dp = os.path.join(work, "spcs", h, f"edge-{ed}.spec")
            register_confined_reg(dp, f"spc:{h}:{ed}")
            live_edge_bytes = open(os.path.join(src, f"edge-{ed}.spec"), "rb").read()
            got_edge_bytes = open(dp, "rb").read()
            if got_edge_bytes != live_edge_bytes:
                raise pp.CustodyError(f"{h}: staged edge-{ed}.spec bytes differ from live frozen package")
            _, crc = g.crc32_file(dp)
            spcs.append({"path": dp, "crc32": crc})

        # Verify derived takeoffs.loc byte-for-byte vs live frozen package
        loc_dst = os.path.join(work, "locs", f"{h}_takeoffs.loc")
        register_confined_reg(loc_dst, f"loc:{h}")
        if open(loc_dst, "rb").read() != open(os.path.join(src, "takeoffs.loc"), "rb").read():
            raise pp.CustodyError(f"{h}: staged takeoffs.loc differs from live frozen package")

        # Verify derived wind_inpgrid byte-for-byte vs live frozen wind.dat
        w_dst = os.path.join(work, "winds", f"{h}_inpgrid.f32")
        register_confined_reg(w_dst, f"wind:{h}")
        want_w = pp.parse_wind_dat_to_inpgrid_f32(os.path.join(src, "wind.dat"))
        if open(w_dst, "rb").read() != want_w:
            raise pp.CustodyError(f"{h}: staged wind_inpgrid.f32 differs from live frozen wind.dat")
        wb, wc = g.crc32_file(w_dst)

        # Verify ABS serial oracle (parent.mat + takeoffs.spec) with require_spec=True
        rd = os.path.join(work, "ser", h)
        ref_mat = os.path.join(rd, "parent.mat")
        ref_spec = os.path.join(rd, "takeoffs.spec")
        register_confined_reg(ref_mat, f"abs_ref_mat:{h}")
        register_confined_reg(ref_spec, f"abs_ref_spec:{h}")
        inp_fp = pp.hour_input_fingerprint(src, shared, deck, serial_sha, pkg_sums_sha)
        if not pp.parent_mat_cache_valid(rd, inp_fp, serial_sha, pkg_sums_sha, kit_root=work, require_spec=True):
            raise pp.CustodyError(f"{h}: serial ABS parent.mat/takeoffs.spec custody invalid or unsealed")

        # Verify REL serial oracles on canonical h01 (i=0) and h03 (i=2) with require_spec=True
        if i in (0, 2):
            deck_rel = make_rel_deck(deck)
            rd_rel = os.path.join(work, "ser_rel", h)
            rel_mat = os.path.join(rd_rel, "parent.mat")
            rel_spec = os.path.join(rd_rel, "takeoffs.spec")
            register_confined_reg(rel_mat, f"rel_ref_mat:{h}")
            register_confined_reg(rel_spec, f"rel_ref_spec:{h}")
            rel_fp = pp.hour_input_fingerprint(src, shared, deck_rel, serial_sha, pkg_sums_sha)
            if not pp.parent_mat_cache_valid(rd_rel, rel_fp, serial_sha, pkg_sums_sha, kit_root=work, require_spec=True):
                raise pp.CustodyError(f"{h}: serial REL parent.mat/takeoffs.spec custody invalid or unsealed")
            rel_refs[h] = rel_spec

        # Strictly cross-check kit.json's hour entry against canonical live-reconstructed record (catches h11->h12 swap!)
        km = raw_hours[i]
        expected_rec = {
            "hour": h,
            "wlev_text": live_wlev,
            "src": src,
            "loc_path": loc_dst,
            "wind_inpgrid": {"format": "inpgrid", "path": w_dst, "bytes": wb, "crc32": wc},
            "spcs": spcs,
            "ref_mat": ref_mat,
            "ref_spec": ref_spec,
        }
        if not isinstance(km, dict) or km != expected_rec:
            raise pp.CustodyError(f"kit.json hours[{i}] ({h}) does not match live canonical record (substituted/tampered)")
        hours_meta.append(expected_rec)

    if kit_raw.get("projid") != proj_pair[0] or kit_raw.get("projnr") != proj_pair[1]:
        raise pp.CustodyError("kit.json projid/projnr mismatch vs live decks")
    if kit_raw.get("rel_refs") != rel_refs:
        raise pp.CustodyError("kit.json rel_refs mismatch vs canonical REL oracle paths")

    union_loc = os.path.join(work, "locs", "union_takeoffs.loc")
    register_confined_reg(union_loc, "union_takeoffs_loc")
    want_union_txt = pp.build_union_takeoffs_loc(live_srcs)
    if open(union_loc, "r", encoding="ascii").read() != want_union_txt:
        raise pp.CustodyError("staged union_takeoffs.loc differs from live frozen package")
    if kit_raw.get("union_loc") != union_loc:
        raise pp.CustodyError("kit.json union_loc path mismatch")
    union_lines = [ln.strip() for ln in want_union_txt.splitlines() if ln.strip()]
    union_xy = [[float(ln.split()[0]), float(ln.split()[1])] for ln in union_lines]
    union_map = {(round(x, 10), round(y, 10)): idx for idx, (x, y) in enumerate(union_xy)}
    h0_lines = [ln.strip() for ln in open(hours_meta[0]["loc_path"], "r", encoding="ascii") if ln.strip()]
    h0_indices = [union_map[(round(float(ln.split()[0]), 10), round(float(ln.split()[1]), 10))] for ln in h0_lines]

    return {
        "pkg_root": pkg_root,
        "pdir": pdir,
        "shared": shared,
        "custody_before": custody_before,
        "pkg_sums_sha": pkg_sums_sha,
        "serial_sha": serial_sha,
        "base_capsule": base_cap,
        "union_loc": union_loc,
        "union_xy": union_xy,
        "h0_indices": h0_indices,
        "projid": proj_pair[0],
        "projnr": proj_pair[1],
        "hours": hours_meta,
        "rel_refs": rel_refs,
    }


def _build_neg_caps_fresh(work, base_cap):
    """Derive canonical mutated negative capsules directly from the verified base capsule."""
    neg_cap_dir = os.path.join(work, "neg", "caps")
    pp._safe_makedirs(work, neg_cap_dir)
    neg_caps = {}
    for nm, drop, rep in (
        ("no_inrhog", ("INRHOG",), None),
        ("no_dec_spec", ("DEC_SPEC",), None),
        ("no_ovexcv", ("OVEXCV22",), None),
        ("no_xoffs", ("XOFFS",), None),
        ("no_bnaut", ("BNAUT",), None),
        ("no_version", ("SWAN.VERSION",), None),
        ("inrhog1", (), {"INRHOG": 1}),
        ("dec_spec5", (), {"DEC_SPEC": 5}),
        ("icur1", (), {"ICUR": 1}),
    ):
        p_out = os.path.join(neg_cap_dir, f"neg_{nm}.swgc")
        rewrite_capsule(base_cap, p_out, drop_names=drop, replace_i32=rep)
        neg_caps[nm] = p_out
    return neg_caps


def run_gpu_cmd(a):
    work = os.path.abspath(a.work)
    build = os.path.abspath(a.build)
    # A3: Validate --out destination strictly BEFORE touching filesystem or kit; NEVER pre-unlink!
    cand_pkg = os.path.abspath(pp.default_pkg_root()) if os.environ.get("SWG_DATA") else None
    gpu_prot_files = [
        a.serial_exe,
        os.path.join(build, "swg-serve"),
        os.path.join(build, "swg-serve_prod"),
        os.path.join(build, "swg-serve_val"),
        os.path.join(build, "swg-serve_fault"),
        os.path.join(build, "host", "swangpu"),
        os.path.join(build, "val", "host", "swangpu"),
        os.path.abspath(__file__),
    ]
    try:
        out_json = _validate_out_dest(a.out, pkg_root=cand_pkg, work=work, build=build,
                                      protected_files=gpu_prot_files)
        bins = _require_gpu_binaries(build)
        kit = verify_and_reconstruct_kit(work, a.serial_exe, val_exe=bins["val_exe"])
        # Re-check --out against live resolved pkg_root + verified paths too
        _validate_out_dest(out_json, pkg_root=kit["pkg_root"], work=work, build=build,
                           protected_files=gpu_prot_files)
    except pp.CustodyError as exc:
        sys.stderr.write(f"ERROR: run-gpu custody/precondition failed without writing --out: {exc}\n")
        return 1

    pkg_root = kit["pkg_root"]
    pkg_sums_sha = kit["pkg_sums_sha"]
    custody_before = kit["custody_before"]
    shared = kit["shared"]
    serve_rel = bins["serve_rel"]
    serve_prod = bins["serve_prod"]
    serve_val = bins["serve_val"]
    serve_fault = bins["serve_fault"]
    cli_exe = bins["cli_exe"]

    out_gpu = os.path.join(work, "out_gpu")
    pp._safe_rmtree(work, out_gpu)
    pp._safe_makedirs(work, out_gpu)
    neg_dir = os.path.join(work, "neg")
    pp._safe_rmtree(work, neg_dir)
    pp._safe_makedirs(work, neg_dir)
    kit["neg_caps"] = _build_neg_caps_fresh(work, kit["base_capsule"])

    checks = []
    timings = {}

    def check(name, cond, **kw):
        rec = {"name": name, "pass": bool(cond)}
        if kw:
            rec.update(kw)
        checks.append(rec)
        print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f" {kw}" if not cond else ""), flush=True)

    hours_meta = kit["hours"]
    base_cap = kit["base_capsule"]
    union_loc = kit["union_loc"]
    projid, projnr = kit["projid"], kit["projnr"]
    qty_kws = [q[1] for q in pp.QTY]

    try:
        # ---- Group A & B & C1..C10 on release swg-serve (CUDA)
        srv = g.ServeClient(serve_rel, [work], backend="cuda")
        try:
            st0 = srv.must({"op": "stats"})
            base_allocs, base_bytes = st0["device_allocs"], st0["device_bytes"]

            # A1: 12h Tenerife parent — ONE load_stage21 (hetero, auto tile, graph/warp, specout ABS) + ONE run_stage21 (inpgrid)
            t0 = time.monotonic()
            ld_g = srv.must({
                "op": "load_stage21", "name": "p12_graph", "capsule": base_cap,
                "heterogeneous_wlev": True, "max_tile": "auto", "executor": "graph", "mapping": "warp",
                "roi": {"qty": qty_kws},
                "specout": {"points_file": union_loc, "freq_kind": "abs", "projid": projid, "projnr": projnr},
            })
            t_load_g = time.monotonic() - t0
            check("A1.load_graph_echo",
                  ld_g.get("specout_points") == 54 and ld_g.get("specout_freq_kind") == "abs" and
                  is_strict_int(ld_g.get("specout_bytes_device")) and ld_g["specout_bytes_device"] > 0 and
                  ld_g.get("wind_inpgrid") is True and ld_g.get("heterogeneous_wlev") is True and
                  ld_g.get("executor") == "graph" and ld_g.get("mapping") == "warp",
                  effective_tile=ld_g.get("effective_tile"), specout_bytes=ld_g.get("specout_bytes_device"))
            st_pre = srv.must({"op": "stats"})
            hrs_g = [make_hour_req(m, os.path.join(out_gpu, f"g_{m['hour']}.mat"),
                                   os.path.join(out_gpu, f"g_{m['hour']}.spec")) for m in hours_meta]
            t0 = time.monotonic()
            rn_g = srv.must({"op": "run_stage21", "name": "p12_graph", "hours": hrs_g, "job": "p12_graph"})
            t_run_g = time.monotonic() - t0
            st_post = srv.must({"op": "stats"})
            cmp_g = compare_12h(hours_meta, out_gpu, "g")
            check("A1.cuda_graph_12h_0bit_mat_0byte_spec",
                  cmp_g["ok"] and rn_g.get("outputs_written") == 24 and
                  st_post["device_allocs"] == st_pre["device_allocs"] and
                  rn_g.get("graph_rebuilds") == 0 and float(rn_g.get("specout_us", 0.0)) > 0.0 and
                  all(hr.get("specout_points") in (53, 54) and hr.get("specout_bytes", 0) > 300000 for hr in rn_g["hours"]),
                  mat_floats=cmp_g["mat_floats"], mat_diffs=cmp_g["mat_bit_diffs"],
                  spec_bytes=cmp_g["spec_bytes"], spec_diffs=cmp_g["spec_byte_diffs"],
                  alloc_delta=st_post["device_allocs"] - st_pre["device_allocs"],
                  specout_us=rn_g.get("specout_us"), bad=cmp_g["bad"])
            # Warm repeat for clean [M] timing
            hrs_gw = [make_hour_req(m, os.path.join(out_gpu, f"gw_{m['hour']}.mat"),
                                    os.path.join(out_gpu, f"gw_{m['hour']}.spec")) for m in hours_meta]
            t0 = time.monotonic()
            rn_gw = srv.must({"op": "run_stage21", "name": "p12_graph", "hours": hrs_gw, "job": "p12_graph_warm"})
            t_run_gw = time.monotonic() - t0
            timings["serve_graph_load_s"] = t_load_g
            timings["serve_graph_12h_cold_s"] = t_run_g
            timings["serve_graph_12h_warm_s"] = t_run_gw
            timings["serve_graph_effective_tile"] = ld_g.get("effective_tile")
            timings["serve_graph_phase_us"] = {k: rn_gw.get(k) for k in ("validate_read_us", "tables_us", "rebind_us",
                                                                         "forcing_us", "stage_us", "solve_us",
                                                                         "roi_mat_us", "specout_us", "write_us")}
            srv.must({"op": "unload_stage21", "name": "p12_graph"})
            st_un = srv.must({"op": "stats"})
            check("A1.unload_frees_all_device_allocs",
                  st_un["device_allocs"] == base_allocs and st_un["device_bytes"] == base_bytes,
                  got=(st_un["device_allocs"], st_un["device_bytes"]), want=(base_allocs, base_bytes))

            # A2: 12h Tenerife parent on CUDA levels/warp
            ld_l = srv.must({
                "op": "load_stage21", "name": "p12_levels", "capsule": base_cap,
                "heterogeneous_wlev": True, "max_tile": "auto", "executor": "levels", "mapping": "warp",
                "roi": {"qty": qty_kws},
                "specout": {"points_file": union_loc, "freq_kind": "abs", "projid": projid, "projnr": projnr},
            })
            st_pre_l = srv.must({"op": "stats"})
            hrs_l = [make_hour_req(m, os.path.join(out_gpu, f"l_{m['hour']}.mat"),
                                   os.path.join(out_gpu, f"l_{m['hour']}.spec")) for m in hours_meta]
            t0 = time.monotonic()
            rn_l = srv.must({"op": "run_stage21", "name": "p12_levels", "hours": hrs_l, "job": "p12_levels"})
            timings["serve_levels_12h_s"] = time.monotonic() - t0
            st_post_l = srv.must({"op": "stats"})
            cmp_l = compare_12h(hours_meta, out_gpu, "l")
            check("A2.cuda_levels_12h_0bit_mat_0byte_spec",
                  cmp_l["ok"] and rn_l.get("outputs_written") == 24 and
                  st_post_l["device_allocs"] == st_pre_l["device_allocs"] and ld_l.get("executor") == "levels",
                  mat_diffs=cmp_l["mat_bit_diffs"], spec_diffs=cmp_l["spec_byte_diffs"], bad=cmp_l["bad"])
            srv.must({"op": "unload_stage21", "name": "p12_levels"})

            # B1: freq_kind: "rel" vs pristine serial SPECOUT SPEC2D REL on h01 (53 pts) & h03 (54 pts)
            ld_rel = srv.must({
                "op": "load_stage21", "name": "p_rel", "capsule": base_cap,
                "heterogeneous_wlev": True, "max_tile": 2, "executor": "graph", "mapping": "warp",
                "roi": {"qty": qty_kws},
                "specout": {"points_file": union_loc, "freq_kind": "rel", "projid": projid, "projnr": projnr},
            })
            p_rel_0 = os.path.join(out_gpu, "rel_h01.spec")
            p_rel_2 = os.path.join(out_gpu, "rel_h03.spec")
            rn_rel = srv.must({
                "op": "run_stage21", "name": "p_rel",
                "hours": [
                    make_hour_req(hours_meta[0], out_mat=None, out_spec=p_rel_0),
                    make_hour_req(hours_meta[2], out_mat=None, out_spec=p_rel_2, use_hour_loc=False),
                ],
            })
            sb0, rb0, sd0, _ = pp.compare_specout_bytes(p_rel_0, kit["rel_refs"][hours_meta[0]["hour"]])
            sb2, rb2, sd2, _ = pp.compare_specout_bytes(p_rel_2, kit["rel_refs"][hours_meta[2]["hour"]])
            check("B1.cuda_rel_freq_0byte_diffs",
                  ld_rel.get("specout_freq_kind") == "rel" and rn_rel.get("outputs_written") == 2 and
                  sd0 == 0 and sb0 == rb0 and sb0 > 0 and sd2 == 0 and sb2 == rb2 and sb2 > 0,
                  h0=(sb0, rb0, sd0), h2=(sb2, rb2, sd2))
            srv.must({"op": "unload_stage21", "name": "p_rel"})

            # B2: Inline "xy" + "specout_indices" + default freq_kind="abs" (omitted) + B4 specout_out-only + B5 mixed
            ld_xy = srv.must({
                "op": "load_stage21", "name": "p_xy", "capsule": base_cap,
                "heterogeneous_wlev": True, "max_tile": 4, "executor": "graph", "mapping": "warp",
                "roi": {"qty": qty_kws},
                "specout": {"xy": kit["union_xy"], "projid": projid, "projnr": projnr},
            })
            p_xy_0 = os.path.join(out_gpu, "xy_h01.spec")
            p_xy_2 = os.path.join(out_gpu, "xy_h03.spec")
            rn_xy = srv.must({
                "op": "run_stage21", "name": "p_xy",
                "hours": [
                    make_hour_req(hours_meta[0], out_mat=None, out_spec=p_xy_0, spec_indices=kit["h0_indices"]),
                    make_hour_req(hours_meta[2], out_mat=None, out_spec=p_xy_2, use_hour_loc=False),
                ],
            })
            _, _, xsd0, _ = pp.compare_specout_bytes(p_xy_0, hours_meta[0]["ref_spec"])
            _, _, xsd2, _ = pp.compare_specout_bytes(p_xy_2, hours_meta[2]["ref_spec"])
            check("B2_B4.inline_xy_indices_and_specout_only",
                  ld_xy.get("specout_points") == 54 and ld_xy.get("specout_freq_kind") == "abs" and
                  rn_xy.get("outputs_written") == 2 and
                  rn_xy["hours"][0]["output"] is None and rn_xy["hours"][0]["mat_crc32"] is None and
                  rn_xy["hours"][0]["mat_bytes"] == 0 and rn_xy["hours"][0]["specout_points"] == 53 and
                  rn_xy["hours"][1]["specout_points"] == 54 and xsd0 == 0 and xsd2 == 0,
                  xsd=(xsd0, xsd2))

            # B5: Mixed hours (h0 MAT-only, h1 SPECOUT-only, h2 BOTH) -> outputs_written == 4
            pm0 = os.path.join(out_gpu, "mix_h0.mat")
            ps1 = os.path.join(out_gpu, "mix_h1.spec")
            pm2 = os.path.join(out_gpu, "mix_h2.mat")
            ps2 = os.path.join(out_gpu, "mix_h2.spec")
            rn_mix = srv.must({
                "op": "run_stage21", "name": "p_xy",
                "hours": [
                    make_hour_req(hours_meta[0], out_mat=pm0, out_spec=None),
                    make_hour_req(hours_meta[1], out_mat=None, out_spec=ps1),
                    make_hour_req(hours_meta[2], out_mat=pm2, out_spec=ps2, use_hour_loc=False),
                ],
            })
            _, m0_d, _ = g.mat_compare(pm0, hours_meta[0]["ref_mat"], pp.QTY)
            _, _, s1_d, _ = pp.compare_specout_bytes(ps1, hours_meta[1]["ref_spec"])
            _, m2_d, _ = g.mat_compare(pm2, hours_meta[2]["ref_mat"], pp.QTY)
            _, _, s2_d, _ = pp.compare_specout_bytes(ps2, hours_meta[2]["ref_spec"])
            check("B5.mixed_mat_only_spec_only_and_both",
                  rn_mix.get("outputs_written") == 4 and m0_d == 0 and s1_d == 0 and m2_d == 0 and s2_d == 0 and
                  "specout_out" not in rn_mix["hours"][0] and rn_mix["hours"][1]["output"] is None and
                  rn_mix["hours"][2]["output"] == pm2 and rn_mix["hours"][2]["specout_out"] == ps2,
                  diffs=(m0_d, s1_d, m2_d, s2_d))
            srv.must({"op": "unload_stage21", "name": "p_xy"})

            # B3: Default all-points mode on 53-pt load across h01, h02, h05 (no specout_points_file)
            srv.must({
                "op": "load_stage21", "name": "p53", "capsule": base_cap,
                "heterogeneous_wlev": True, "max_tile": 3, "executor": "graph", "mapping": "warp",
                "roi": {"qty": qty_kws},
                "specout": {"points_file": hours_meta[0]["loc_path"], "freq_kind": "abs",
                            "projid": projid, "projnr": projnr},
            })
            hrs_53 = [make_hour_req(hours_meta[idx], out_mat=None,
                                    out_spec=os.path.join(out_gpu, f"p53_{idx}.spec"), use_hour_loc=False)
                      for idx in (0, 1, 4)]
            rn_53 = srv.must({"op": "run_stage21", "name": "p53", "hours": hrs_53})
            d53 = [pp.compare_specout_bytes(os.path.join(out_gpu, f"p53_{idx}.spec"), hours_meta[idx]["ref_spec"])[2]
                   for idx in (0, 1, 4)]
            check("B3.default_all_points_53pt_0byte_diffs", rn_53.get("outputs_written") == 3 and d53 == [0, 0, 0],
                  d53=d53)
            srv.must({"op": "unload_stage21", "name": "p53"})

            # B6: streams: 2 (BOTH heterogeneous_wlev: true AND legacy heterogeneous_wlev: false!)
            for tag, hetero_b in (("hetero_s2", True), ("legacy_s2", False)):
                ld_s2 = srv.must({
                    "op": "load_stage21", "name": tag, "capsule": base_cap,
                    "heterogeneous_wlev": hetero_b, "streams": 2, "max_tile": 2, "executor": "levels", "mapping": "warp",
                    "roi": {"qty": qty_kws},
                    "specout": {"points_file": union_loc, "freq_kind": "abs", "projid": projid, "projnr": projnr},
                })
                st_s2_0 = srv.must({"op": "stats"})
                hrs_s2 = [make_hour_req(hours_meta[idx], os.path.join(out_gpu, f"{tag}_{idx}.mat"),
                                        os.path.join(out_gpu, f"{tag}_{idx}.spec")) for idx in range(4)]
                rn_s2 = srv.must({"op": "run_stage21", "name": tag, "hours": hrs_s2, "group_by_wlev": False})
                st_s2_1 = srv.must({"op": "stats"})
                ok_s2 = (rn_s2.get("outputs_written") == 8 and st_s2_1["device_allocs"] == st_s2_0["device_allocs"] and
                         rn_s2.get("streams_used") == 2 and ld_s2.get("specout_bytes_device", 0) > 0)
                for idx in range(4):
                    _, md, _ = g.mat_compare(os.path.join(out_gpu, f"{tag}_{idx}.mat"), hours_meta[idx]["ref_mat"], pp.QTY)
                    _, _, sd, _ = pp.compare_specout_bytes(os.path.join(out_gpu, f"{tag}_{idx}.spec"), hours_meta[idx]["ref_spec"])
                    if md != 0 or sd != 0:
                        ok_s2 = False
                check(f"B6.streams2_{tag}_0bit_0byte", ok_s2, streams_used=rn_s2.get("streams_used"))
                srv.must({"op": "unload_stage21", "name": tag})
            st_after_s2 = srv.must({"op": "stats"})
            check("B6.streams2_unload_clean", st_after_s2["device_allocs"] == base_allocs and
                  st_after_s2["device_bytes"] == base_bytes)

            # B7: prep_threads: 1 vs 4 identical CRCs & 0 byte diffs
            crcs_pt = {}
            for pt in (1, 4):
                srv.must({
                    "op": "load_stage21", "name": f"pt{pt}", "capsule": base_cap,
                    "heterogeneous_wlev": True, "max_tile": 2, "prep_threads": pt, "executor": "graph", "mapping": "warp",
                    "roi": {"qty": qty_kws},
                    "specout": {"points_file": union_loc, "freq_kind": "abs", "projid": projid, "projnr": projnr},
                })
                hrs_pt = [make_hour_req(hours_meta[idx], os.path.join(out_gpu, f"pt{pt}_{idx}.mat"),
                                        os.path.join(out_gpu, f"pt{pt}_{idx}.spec")) for idx in range(4)]
                rn_pt = srv.must({"op": "run_stage21", "name": f"pt{pt}", "hours": hrs_pt, "group_by_wlev": False})
                crcs_pt[pt] = [(hr["mat_crc32"], hr["specout_crc32"]) for hr in rn_pt["hours"]]
                srv.must({"op": "unload_stage21", "name": f"pt{pt}"})
            check("B7.prep_threads_1_vs_4_identical", crcs_pt[1] == crcs_pt[4] and len(crcs_pt[1]) == 4,
                  pt1=crcs_pt[1], pt4=crcs_pt[4])

            # ---- Group C: Fail-closed negatives
            # C1: specout_out / specout_points_file / specout_indices when load_stage21 had NO specout
            ld_no = srv.must({
                "op": "load_stage21", "name": "no_spec", "capsule": base_cap,
                "heterogeneous_wlev": True, "max_tile": 2, "roi": {"qty": qty_kws},
            })
            check("C1.load_without_specout_echoes_zero",
                  ld_no.get("specout_points") == 0 and ld_no.get("specout_freq_kind") == "" and
                  ld_no.get("specout_bytes_device") == 0)
            p_c1_m = os.path.join(neg_dir, "c1.mat")
            p_c1_s = os.path.join(neg_dir, "c1.spec")
            r_c1 = srv.call({"op": "run_stage21", "name": "no_spec",
                             "hours": [make_hour_req(hours_meta[0], p_c1_m, p_c1_s, use_hour_loc=False)]})
            r_c1_nomat = srv.call({"op": "run_stage21", "name": "no_spec",
                                   "hours": [make_hour_req(hours_meta[0], None, None)]})
            check("C1.refuse_specout_out_without_load_specout",
                  r_c1.get("ok") is False and r_c1.get("outputs_written") == 0 and
                  "specout" in str(r_c1.get("error", "")) and
                  not os.path.exists(p_c1_m) and not os.path.exists(p_c1_s) and
                  r_c1_nomat.get("ok") is False and "output" in str(r_c1_nomat.get("error", "")),
                  err=r_c1.get("error"))
            srv.must({"op": "unload_stage21", "name": "no_spec"})

            # C2: Pre-#72 legacy capsules (missing each attestation flag & SWAN.VERSION) refused with recapture hint
            for nm in ("no_inrhog", "no_dec_spec", "no_ovexcv", "no_xoffs", "no_bnaut", "no_version"):
                rr = srv.call({
                    "op": "load_stage21", "name": f"leg_{nm}", "capsule": kit["neg_caps"][nm],
                    "heterogeneous_wlev": True, "max_tile": 1, "roi": {"qty": qty_kws},
                    "specout": {"points_file": union_loc, "freq_kind": "abs"},
                })
                check(f"C2.refuse_legacy_capsule_{nm}",
                      rr.get("ok") is False and "recapture" in str(rr.get("error", "")).lower(),
                      err=rr.get("error"))

            # C3: Mutated INRHOG=1, DEC_SPEC=5, ICUR=1+ABS refused fail-closed
            for nm, fk, expect_sub in (("inrhog1", "abs", "INRHOG=1"), ("dec_spec5", "abs", "NDEC=4"),
                                       ("icur1", "abs", "cur")):
                rr = srv.call({
                    "op": "load_stage21", "name": f"mut_{nm}", "capsule": kit["neg_caps"][nm],
                    "heterogeneous_wlev": True, "max_tile": 1, "roi": {"qty": qty_kws},
                    "specout": {"points_file": union_loc, "freq_kind": fk},
                })
                check(f"C3.refuse_{nm}_{fk}", rr.get("ok") is False and expect_sub.lower() in str(rr.get("error", "")).lower(),
                      err=rr.get("error"))

            # C4: Malformed points_file & malformed xy
            bad_pts = {
                "empty": "",
                "one_tok": "-16.75\n",
                "three_tok": "-16.75 28.07 1.0\n",
                "comment": "$ comment\n-16.75 28.07\n",
                "nan": "nan 28.07\n",
                "ctrl": "-16.75 \x07 28.07\n",
            }
            for tag, txt in bad_pts.items():
                bp = os.path.join(neg_dir, f"bad_{tag}.loc")
                with open(bp, "wb") as f:
                    f.write(txt.encode("latin1"))
                rr = srv.call({
                    "op": "load_stage21", "name": f"bp_{tag}", "capsule": base_cap,
                    "heterogeneous_wlev": True, "max_tile": 1, "roi": {"qty": qty_kws},
                    "specout": {"points_file": bp, "freq_kind": "abs"},
                })
                check(f"C4.refuse_bad_points_file_{tag}", rr.get("ok") is False, err=rr.get("error"))

            for tag, bad_xy in (("empty", []), ("bad_len", [[-16.75]]), ("non_num", [["x", 28.0]]),
                                ("bad_width", [[1e7, 28.0]])):
                rr = srv.call({
                    "op": "load_stage21", "name": f"bxy_{tag}", "capsule": base_cap,
                    "heterogeneous_wlev": True, "max_tile": 1, "roi": {"qty": qty_kws},
                    "specout": {"xy": bad_xy, "freq_kind": "abs"},
                })
                check(f"C4.refuse_bad_xy_{tag}", rr.get("ok") is False, err=rr.get("error"))

            # C5: Schema errors inside specout
            for tag, bad_so in (
                ("not_obj", "abc"),
                ("unknown_key", {"points_file": union_loc, "freq_kind": "abs", "extra": 1}),
                ("both_pf_xy", {"points_file": union_loc, "xy": [[-16.75, 28.07]], "freq_kind": "abs"}),
                ("neither_pf_xy", {"freq_kind": "abs"}),
                ("bad_freq_kind", {"points_file": union_loc, "freq_kind": "ABS"}),
                ("long_projid", {"points_file": union_loc, "projid": "12345678901234567"}),
                ("long_projnr", {"points_file": union_loc, "projnr": "12345"}),
            ):
                rr = srv.call({
                    "op": "load_stage21", "name": f"sc_{tag}", "capsule": base_cap,
                    "heterogeneous_wlev": True, "max_tile": 1, "roi": {"qty": qty_kws},
                    "specout": bad_so,
                })
                check(f"C5.refuse_schema_{tag}", rr.get("ok") is False, err=rr.get("error"))

            # C6..C10: Load a basin with specout to test run_stage21 negatives
            srv.must({
                "op": "load_stage21", "name": "neg_b", "capsule": base_cap,
                "heterogeneous_wlev": True, "max_tile": 2, "executor": "graph", "mapping": "warp",
                "roi": {"qty": qty_kws},
                "specout": {"points_file": union_loc, "freq_kind": "abs", "projid": projid, "projnr": projnr},
            })

            # C6: neither output nor specout_out; specout_points_file without specout_out; both selectors;
            #     unknown point in specout_points_file; out-of-range specout_indices
            unknown_loc = os.path.join(neg_dir, "unknown_pt.loc")
            with open(unknown_loc, "w", encoding="ascii") as f:
                f.write("-16.123456 28.123456\n")
            c6_cases = [
                ("neither_out", make_hour_req(hours_meta[0], None, None)),
                ("pf_without_specout", dict(make_hour_req(hours_meta[0], os.path.join(neg_dir, "c6a.mat"), None),
                                            specout_points_file=hours_meta[0]["loc_path"])),
                ("both_selectors", dict(make_hour_req(hours_meta[0], None, os.path.join(neg_dir, "c6b.spec")),
                                        specout_indices=[0])),
                ("point_not_in_plan", dict(make_hour_req(hours_meta[0], None, os.path.join(neg_dir, "c6c.spec"),
                                                         use_hour_loc=False), specout_points_file=unknown_loc)),
                ("idx_neg", make_hour_req(hours_meta[0], None, os.path.join(neg_dir, "c6d.spec"), spec_indices=[-1])),
                ("idx_oob", make_hour_req(hours_meta[0], None, os.path.join(neg_dir, "c6e.spec"), spec_indices=[54])),
            ]
            for tag, hobj in c6_cases:
                rr = srv.call({"op": "run_stage21", "name": "neg_b", "hours": [hobj]})
                check(f"C6.refuse_{tag}", rr.get("ok") is False and rr.get("outputs_written") == 0, err=rr.get("error"))

            # C7: Path escape (outside allow-root + symlink)
            sym_spec = os.path.join(neg_dir, "sym_out.spec")
            os.symlink("/tmp/escape_target.spec", sym_spec)
            for tag, req in (
                ("load_escape_pf", {
                    "op": "load_stage21", "name": "esc_pf", "capsule": base_cap,
                    "heterogeneous_wlev": True, "max_tile": 1, "roi": {"qty": qty_kws},
                    "specout": {"points_file": "/etc/hosts", "freq_kind": "abs"},
                }),
                ("run_escape_specout", {
                    "op": "run_stage21", "name": "neg_b",
                    "hours": [make_hour_req(hours_meta[0], None, "/tmp/swg_escape_out.spec", use_hour_loc=False)],
                }),
                ("run_symlink_specout", {
                    "op": "run_stage21", "name": "neg_b",
                    "hours": [make_hour_req(hours_meta[0], None, sym_spec, use_hour_loc=False)],
                }),
            ):
                rr = srv.call(req)
                check(f"C7.refuse_{tag}", rr.get("ok") is False, err=rr.get("error"))
            os.unlink(sym_spec)

            # C8: Output path collisions (h0.output == h0.specout_out, h0.spec == h1.spec, h0.out == h1.spec)
            coll_a = os.path.join(neg_dir, "coll_a.out")
            coll_b = os.path.join(neg_dir, "coll_b.out")
            for tag, hrs_c in (
                ("same_hour_mat_eq_spec", [make_hour_req(hours_meta[0], coll_a, coll_a, use_hour_loc=False)]),
                ("cross_hour_spec_eq_spec", [
                    make_hour_req(hours_meta[0], None, coll_a, use_hour_loc=False),
                    make_hour_req(hours_meta[1], None, coll_a, use_hour_loc=False),
                ]),
                ("cross_hour_mat_eq_spec", [
                    make_hour_req(hours_meta[0], coll_a, coll_b, use_hour_loc=False),
                    make_hour_req(hours_meta[1], None, coll_a, use_hour_loc=False),
                ]),
            ):
                rr = srv.call({"op": "run_stage21", "name": "neg_b", "hours": hrs_c})
                check(f"C8.refuse_collision_{tag}",
                      rr.get("ok") is False and rr.get("outputs_written") == 0 and
                      not os.path.exists(coll_a) and not os.path.exists(coll_b),
                      err=rr.get("error"))

            # C9: wet_mask + specout_out refused fail-closed
            wm_path = os.path.join(neg_dir, "ones_mask.u8")
            with open(wm_path, "wb") as f:
                f.write(bytes([1] * (291 * 195)))
            wmb, wmc = g.crc32_file(wm_path)
            h_wm = make_hour_req(hours_meta[0], os.path.join(neg_dir, "c9.mat"),
                                 os.path.join(neg_dir, "c9.spec"), use_hour_loc=False)
            h_wm["wet_mask"] = {"path": wm_path, "bytes": wmb, "crc32": wmc}
            r_c9 = srv.call({"op": "run_stage21", "name": "neg_b", "hours": [h_wm]})
            check("C9.refuse_wet_mask_with_specout",
                  r_c9.get("ok") is False and r_c9.get("outputs_written") == 0 and
                  (r_c9.get("failure") or {}).get("code") == "refused" and
                  "wet_mask" in str(r_c9.get("error", "")),
                  err=r_c9.get("error"))

            # C10: Phase-2 solve error (1e38 wind on hour 1) publishes ZERO .mat AND ZERO .spec; server stays healthy!
            ovf_w = os.path.join(neg_dir, "ovf_wind_inpgrid.f32")
            with open(ovf_w, "wb") as f:
                f.write(struct.pack("<1260f", *([1e38] * 1260)))
            ob, oc = g.crc32_file(ovf_w)
            p10_m0 = os.path.join(neg_dir, "c10_h0.mat")
            p10_s0 = os.path.join(neg_dir, "c10_h0.spec")
            p10_m1 = os.path.join(neg_dir, "c10_h1.mat")
            p10_s1 = os.path.join(neg_dir, "c10_h1.spec")
            r_c10 = srv.call({
                "op": "run_stage21", "name": "neg_b", "group_by_wlev": False,
                "hours": [
                    make_hour_req(hours_meta[0], p10_m0, p10_s0),
                    make_hour_req(hours_meta[1], p10_m1, p10_s1,
                                  wind_override={"format": "inpgrid", "path": ovf_w, "bytes": ob, "crc32": oc}),
                ],
            })
            # Follow-up clean run proves server survived intact
            p10_ok_s = os.path.join(neg_dir, "c10_ok.spec")
            r_c10_ok = srv.must({"op": "run_stage21", "name": "neg_b",
                                 "hours": [make_hour_req(hours_meta[0], None, p10_ok_s)]})
            _, _, c10_sd, _ = pp.compare_specout_bytes(p10_ok_s, hours_meta[0]["ref_spec"])
            check("C10.phase2_error_publishes_zero_files_and_recovers",
                  r_c10.get("ok") is False and r_c10.get("outputs_written") == 0 and
                  all(not os.path.exists(p) for p in (p10_m0, p10_s0, p10_m1, p10_s1)) and
                  r_c10_ok.get("outputs_written") == 1 and c10_sd == 0,
                  err=r_c10.get("error"), recovery_diffs=c10_sd)
            srv.must({"op": "unload_stage21", "name": "neg_b"})

            # C13..C14 (A4): Reversed-WLEV grouped Phase-2 multi-failure on hetero (s=1 & s=2) MUST report hour [0]
            # (IEEE-754 wlev_bits(h02) < wlev_bits(h01), so group_by_wlev=true sorts index 1 into tile 0 and index 0 into tile 1!)
            wlev_h0 = float(hours_meta[0]["wlev_text"])
            wlev_h1 = float(hours_meta[1]["wlev_text"])
            wbits_h0 = struct.unpack("<I", struct.pack("<f", wlev_h0))[0]
            wbits_h1 = struct.unpack("<I", struct.pack("<f", wlev_h1))[0]
            ovf_w_obj = {"format": "inpgrid", "path": ovf_w, "bytes": ob, "crc32": oc}
            for tag, n_st, extra_h in (
                ("C13.a4_reversed_wlev_hetero_s1_reports_hour0", 1, False),
                ("C14.a4_reversed_wlev_hetero_s2_reports_hour0", 2, True),
            ):
                bname = f"a4_{tag[:3].lower()}"
                srv.must({
                    "op": "load_stage21", "name": bname, "capsule": base_cap,
                    "heterogeneous_wlev": True, "max_tile": 1, "streams": n_st, "executor": "levels",
                    "mapping": "warp", "roi": {"qty": qty_kws},
                    "specout": {"points_file": union_loc, "freq_kind": "abs", "projid": projid, "projnr": projnr},
                })
                pm0 = os.path.join(neg_dir, f"{bname}_h0.mat")
                ps0 = os.path.join(neg_dir, f"{bname}_h0.spec")
                pm1 = os.path.join(neg_dir, f"{bname}_h1.mat")
                ps1 = os.path.join(neg_dir, f"{bname}_h1.spec")
                pm2 = os.path.join(neg_dir, f"{bname}_h2.mat")
                ps2 = os.path.join(neg_dir, f"{bname}_h2.spec")
                hrs_a4 = [
                    make_hour_req(hours_meta[0], pm0, ps0, wind_override=ovf_w_obj),
                    make_hour_req(hours_meta[1], pm1, ps1, wind_override=ovf_w_obj),
                ]
                out_list = [pm0, ps0, pm1, ps1]
                if extra_h:
                    hrs_a4.append(make_hour_req(hours_meta[2], pm2, ps2))
                    out_list.extend([pm2, ps2])
                ra4 = srv.call({"op": "run_stage21", "name": bname, "group_by_wlev": True, "hours": hrs_a4})
                fa4 = ra4.get("failure") or {}
                rec_s = os.path.join(neg_dir, f"{bname}_rec.spec")
                ra4_ok = srv.must({"op": "run_stage21", "name": bname,
                                   "hours": [make_hour_req(hours_meta[0], None, rec_s)]})
                _, _, rec_sd, _ = pp.compare_specout_bytes(rec_s, hours_meta[0]["ref_spec"])
                check(tag,
                      wbits_h1 < wbits_h0 and ra4.get("ok") is False and ra4.get("outputs_written") == 0 and
                      fa4.get("hour_indices") == [0] and (fa4.get("tile_id") or 0) >= 1 and
                      fa4.get("code") == "non_finite" and
                      all(not os.path.exists(p) for p in out_list) and
                      ra4_ok.get("outputs_written") == 1 and rec_sd == 0,
                      wbits=(hex(wbits_h0), hex(wbits_h1)), tile_id=fa4.get("tile_id"),
                      hour_indices=fa4.get("hour_indices"), code=fa4.get("code"), recovery_diffs=rec_sd)
                srv.must({"op": "unload_stage21", "name": bname})

            # C15 (A4): Legacy grouped WLEV (first-seen order) puts [h0_ok, h2_same_wlev_fail] into tiles 0,1 and
            # h1_other_wlev_fail into tile 2 -> MUST finish tile 2 and report hour_indices == [1] (tile_id == 2)!
            srv.must({
                "op": "load_stage21", "name": "a4_c15", "capsule": base_cap,
                "heterogeneous_wlev": False, "max_tile": 1, "streams": 2, "executor": "levels",
                "mapping": "warp", "roi": {"qty": qty_kws},
                "specout": {"points_file": union_loc, "freq_kind": "abs", "projid": projid, "projnr": projnr},
            })
            c15_outs = [os.path.join(neg_dir, f"c15_{i}.{ext}") for i in range(3) for ext in ("mat", "spec")]
            r_c15 = srv.call({
                "op": "run_stage21", "name": "a4_c15", "group_by_wlev": True,
                "hours": [
                    make_hour_req(hours_meta[0], c15_outs[0], c15_outs[1], label="c15_h0_ok"),
                    make_hour_req(hours_meta[1], c15_outs[2], c15_outs[3], label="c15_h1_fail", wind_override=ovf_w_obj),
                    make_hour_req(hours_meta[0], c15_outs[4], c15_outs[5], label="c15_h2_same_wlev_fail", wind_override=ovf_w_obj),
                ],
            })
            f15 = r_c15.get("failure") or {}
            c15_rec = os.path.join(neg_dir, "c15_rec.spec")
            r_c15_ok = srv.must({"op": "run_stage21", "name": "a4_c15",
                                 "hours": [make_hour_req(hours_meta[0], None, c15_rec)]})
            _, _, c15_sd, _ = pp.compare_specout_bytes(c15_rec, hours_meta[0]["ref_spec"])
            check("C15.a4_reversed_wlev_legacy_s2_reports_hour1_from_tile2",
                  r_c15.get("ok") is False and r_c15.get("outputs_written") == 0 and
                  f15.get("hour_indices") == [1] and f15.get("tile_id") == 2 and
                  f15.get("code") == "non_finite" and
                  all(not os.path.exists(p) for p in c15_outs) and
                  r_c15_ok.get("outputs_written") == 1 and c15_sd == 0,
                  tile_id=f15.get("tile_id"), hour_indices=f15.get("hour_indices"),
                  code=f15.get("code"), recovery_diffs=c15_sd)
            srv.must({"op": "unload_stage21", "name": "a4_c15"})
        finally:
            rc_s = srv.close()
            check("serve_rel_clean_exit", g.ev.rc_ok(rc_s), rc=rc_s)

        # A4/A2: swg-serve_prod & swg-serve_val are strictly required (zero silent skips!)
        sp = g.ServeClient(serve_prod, [work], backend="cuda", env_extra={"SWG_ADMIT": "implemented"})
        try:
            r_pr = sp.call({
                "op": "load_stage21", "name": "prod_rel_check", "capsule": base_cap,
                "heterogeneous_wlev": True, "max_tile": 2, "executor": "graph", "mapping": "warp",
                "roi": {"qty": qty_kws},
                "specout": {"points_file": union_loc, "freq_kind": "abs", "projid": projid, "projnr": projnr},
            })
            check("A4.prod_release_ignores_swg_admit_fail_closed",
                  r_pr.get("ok") is False and "gpu-validated" in str(r_pr.get("error", "")),
                  err=r_pr.get("error"))
        finally:
            sp.close()

        sv = g.ServeClient(serve_val, [work], backend="cuda")
        try:
            sv.must({
                "op": "load_stage21", "name": "val2", "capsule": base_cap,
                "heterogeneous_wlev": True, "max_tile": 2, "executor": "graph", "mapping": "warp",
                "roi": {"qty": qty_kws},
                "specout": {"points_file": union_loc, "freq_kind": "abs", "projid": projid, "projnr": projnr},
            })
            st_v0 = sv.must({"op": "stats"})
            rv = sv.must({
                "op": "run_stage21", "name": "val2",
                "hours": [
                    make_hour_req(hours_meta[0], os.path.join(out_gpu, "val_h0.mat"),
                                  os.path.join(out_gpu, "val_h0.spec")),
                    make_hour_req(hours_meta[2], os.path.join(out_gpu, "val_h2.mat"),
                                  os.path.join(out_gpu, "val_h2.spec"), use_hour_loc=False),
                ],
            })
            st_v1 = sv.must({"op": "stats"})
            _, _, vd0, _ = pp.compare_specout_bytes(os.path.join(out_gpu, "val_h0.spec"), hours_meta[0]["ref_spec"])
            _, _, vd2, _ = pp.compare_specout_bytes(os.path.join(out_gpu, "val_h2.spec"), hours_meta[2]["ref_spec"])
            check("A4.val_serve_0_allocs_0byte_diffs",
                  rv.get("outputs_written") == 4 and st_v1["device_allocs"] == st_v0["device_allocs"] and
                  vd0 == 0 and vd2 == 0,
                  vd=(vd0, vd2))
            sv.must({"op": "unload_stage21", "name": "val2"})
        finally:
            sv.close()

        # C11: Phase-3b renameat EIO inside dir literally named 'after committing 77 of' (2h x 2 outputs = 4 files,
        #      3rd rename fails -> exact numeric outputs_written == 2, NOT 77, 0 stray .swgtmp.*)
        c11_c = os.path.join(neg_dir, "fail_renameat3.c")
        c11_so = os.path.join(neg_dir, "fail_renameat3.so")
        with open(c11_c, "w", encoding="ascii") as f:
            f.write(
                "#define _GNU_SOURCE\n"
                "#include <dlfcn.h>\n"
                "#include <errno.h>\n"
                "#include <stdatomic.h>\n"
                "static atomic_int g_cnt = 0;\n"
                "int renameat(int odf, const char* op, int ndf, const char* np) {\n"
                "  int (*real_fn)(int, const char*, int, const char*) = dlsym(RTLD_NEXT, \"renameat\");\n"
                "  if (atomic_fetch_add(&g_cnt, 1) == 2) { errno = EIO; return -1; }\n"
                "  return real_fn(odf, op, ndf, np);\n"
                "}\n"
            )
        cc_bin = shutil.which("gcc") or shutil.which("cc") or "gcc"
        pc = subprocess.run([cc_bin, "-shared", "-fPIC", "-O2", c11_c, "-o", c11_so, "-ldl"],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60)
        if pc.returncode != 0:
            g.die(f"C11 shim compile failed: {pc.stdout.decode('utf-8', 'replace')[-300:]}")
        c11_dir = os.path.join(neg_dir, "after committing 77 of")
        os.makedirs(c11_dir, exist_ok=True)
        s11 = g.ServeClient(serve_rel, [work], backend="cuda", env_extra={"LD_PRELOAD": c11_so})
        try:
            s11.must({
                "op": "load_stage21", "name": "c11", "capsule": base_cap,
                "heterogeneous_wlev": True, "max_tile": 2, "executor": "graph", "mapping": "warp",
                "roi": {"qty": qty_kws},
                "specout": {"points_file": union_loc, "freq_kind": "abs", "projid": projid, "projnr": projnr},
            })
            f0m = os.path.join(c11_dir, "h0.mat")
            f0s = os.path.join(c11_dir, "h0.spec")
            f1m = os.path.join(c11_dir, "h1.mat")
            f1s = os.path.join(c11_dir, "h1.spec")
            r11 = s11.call({
                "op": "run_stage21", "name": "c11", "group_by_wlev": False,
                "hours": [
                    make_hour_req(hours_meta[0], f0m, f0s),
                    make_hour_req(hours_meta[1], f1m, f1s),
                ],
            })
            stray = [fn for fn in os.listdir(c11_dir) if ".swgtmp." in fn]
            f11 = r11.get("failure") or {}
            e11 = str(r11.get("error", ""))
            check("C11.phase3_eio_exact_numeric_outputs_written_2",
                  r11.get("ok") is False and is_strict_int(r11.get("outputs_written")) and
                  r11["outputs_written"] == 2 and f11.get("code") == "io" and
                  "after committing 77 of" in e11 and "after committing 2 of 4" in e11 and
                  os.path.isfile(f0m) and os.path.isfile(f0s) and
                  not os.path.exists(f1m) and not os.path.exists(f1s) and not stray,
                  outputs_written=r11.get("outputs_written"), err=e11[:180], stray=stray)
            s11.must({"op": "unload_stage21", "name": "c11"})
        finally:
            s11.close()
            for pr in (c11_c, c11_so):
                if os.path.exists(pr):
                    os.remove(pr)

        # C12 (A2): swg-serve_fault is strictly required (zero silent skip!)
        sf = g.ServeClient(serve_fault, [work], backend="cuda")
        try:
            st_f0 = sf.must({"op": "stats"})
            sf.must({"op": "fault_arm", "n": 3})  # fail on 3rd nest_malloc inside CudaExtractor::prepare
            r_oom = sf.call({
                "op": "load_stage21", "name": "oom_test", "capsule": base_cap,
                "heterogeneous_wlev": True, "max_tile": 1, "executor": "levels", "mapping": "warp",
                "roi": {"qty": qty_kws},
                "specout": {"points_file": union_loc, "freq_kind": "abs", "projid": projid, "projnr": projnr},
            })
            st_f1 = sf.must({"op": "stats"})
            sf.must({"op": "fault_arm", "n": 0})
            check("C12.fault_oom_specout_rollback_zero_leaks",
                  r_oom.get("ok") is False and
                  st_f1["device_allocs"] == st_f0["device_allocs"] and
                  st_f1["device_bytes"] == st_f0["device_bytes"],
                  err=r_oom.get("error"), before=st_f0, after=st_f1)
        finally:
            sf.close()

        # A3: 12x standalone release CLI swangpu (copy-only scratch, timing [M] + 0 bit mat + 0 byte spec!)
        cli_work = os.path.join(work, "tmp", "cli_work")
        pp._safe_rmtree(work, cli_work)
        pp._safe_makedirs(work, cli_work)
        t_cli0 = time.monotonic()
        cli_recs = []
        for m in hours_meta:
            rec = pp.run_cli_hour(cli_exe, m, cli_work, out_gpu, shared, kit_root=work, keep_spec=True)
            cli_recs.append(rec)
        t_cli_tot = time.monotonic() - t_cli0
        pp._safe_rmtree(work, cli_work)
        cmp_cli = compare_12h(hours_meta, out_gpu, "cli", include_xy=True)
        timings["cli_12x_wall_s"] = t_cli_tot
        timings["speedup_warm_run_vs_12x_cli"] = t_cli_tot / timings["serve_graph_12h_warm_s"]
        timings["speedup_load_plus_cold_vs_12x_cli"] = t_cli_tot / (timings["serve_graph_load_s"] + timings["serve_graph_12h_cold_s"])
        timings["rtx_5090_scaling"] = "[U]"
        check("A3.cli_12x_0bit_mat_0byte_spec",
              cmp_cli["ok"] and all(r["rc"] == 0 and r["norm_end"] is True for r in cli_recs),
              cli_s=round(t_cli_tot, 2), serve_warm_s=round(timings["serve_graph_12h_warm_s"], 2),
              speedup=round(timings["speedup_warm_run_vs_12x_cli"], 2), bad=cmp_cli["bad"])
    finally:
        cust_after = pp._check_post_custody(pkg_root, custody_before, pkg_sums_sha, "run-gpu")
        check("custody.canairy_real_pkg_813_intact",
              cust_after["files_ok"] == custody_before["files_checked"] and
              cust_after["sha256sums_sha256"] == pkg_sums_sha,
              files=cust_after["files_ok"])

    EXPECTED_GPU_CHECKS = 64
    n_pass = sum(1 for c in checks if c["pass"] is True)
    rep = {
        "gate": "stage21_parent_serve_gpu",
        "pass": (len(checks) == EXPECTED_GPU_CHECKS and n_pass == EXPECTED_GPU_CHECKS),
        "passed": n_pass,
        "total": len(checks),
        "expected_total": EXPECTED_GPU_CHECKS,
        "timings_qa_host_sm61_measured": timings,
        "checks": checks,
    }
    pp._atomic_write_bytes_excl(out_json, (json.dumps(rep, indent=1) + "\n").encode("utf-8"))
    print(json.dumps({"gate": rep["gate"], "pass": rep["pass"], "passed": n_pass, "total": len(checks),
                      "expected_total": EXPECTED_GPU_CHECKS, "timings": timings}, indent=1), flush=True)
    return 0 if rep["pass"] else 1


def run_cpu_cmd(a):
    work = os.path.abspath(a.work)
    serve_exe = os.path.abspath(a.serve_exe)
    val_exe = os.path.abspath(a.val_exe)
    is_tsan = bool(a.tsan)
    # A3/A1: Validate --out destination strictly BEFORE touching filesystem or kit; NEVER pre-unlink!
    # Protect ALL executables (serial_exe, val_exe, serve_exe, script) AND enclosing CPU/val build roots!
    cand_pkg = os.path.abspath(pp.default_pkg_root()) if os.environ.get("SWG_DATA") else None
    cpu_prot_roots = [os.path.dirname(serve_exe), _enclosing_val_build_root(val_exe)]
    cpu_prot_files = [a.serial_exe, val_exe, serve_exe, os.path.abspath(__file__)]
    try:
        out_json = _validate_out_dest(a.out, pkg_root=cand_pkg, work=work,
                                      protected_roots=cpu_prot_roots, protected_files=cpu_prot_files)
        serve_exe = _require_executable(serve_exe, "swg-serve")
        val_exe = _require_executable(val_exe, "swangpu_val")
        kit = verify_and_reconstruct_kit(work, a.serial_exe, val_exe=val_exe)
        _validate_out_dest(out_json, pkg_root=kit["pkg_root"], work=work,
                           protected_roots=cpu_prot_roots, protected_files=cpu_prot_files)
    except pp.CustodyError as exc:
        sys.stderr.write(f"ERROR: run-cpu custody/precondition failed without writing --out: {exc}\n")
        return 1

    pkg_root = kit["pkg_root"]
    custody_before = kit["custody_before"]
    pkg_sums_sha = kit["pkg_sums_sha"]

    out_dir = os.path.join(work, "out_tsan" if is_tsan else "out_cpu")
    pp._safe_rmtree(work, out_dir)
    pp._safe_makedirs(work, out_dir)

    hours_meta = kit["hours"]
    base_cap = kit["base_capsule"]
    union_loc = kit["union_loc"]
    projid, projnr = kit["projid"], kit["projnr"]
    qty_kws = [q[1] for q in pp.QTY]
    checks = []

    def check(name, cond, **kw):
        rec = {"name": name, "pass": bool(cond)}
        if kw:
            rec.update(kw)
        checks.append(rec)
        print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f" {kw}" if not cond else ""), flush=True)

    env_extra = None
    stderr_log = None
    if is_tsan:
        env_extra = {"TSAN_OPTIONS": "halt_on_error=1:second_deadlock_stack=1"}
        stderr_log = os.path.join(out_dir, "tsan_stderr.log")

    try:
        # Under TSan on Linux 7.0 (FINDINGS E22), run swg-serve via `setarch <arch> -R`
        if is_tsan:
            cmd = ["setarch", os.uname().machine, "-R", serve_exe, "--backend", "cpu", "--allow-root", work]
            env = dict(os.environ)
            env.update(env_extra)
            err_f = open(stderr_log, "wb")
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err_f,
                                    text=True, bufsize=1, env=env)
            req_id = [0]

            def call(obj):
                req_id[0] += 1
                q = dict(obj, id=req_id[0])
                proc.stdin.write(json.dumps(q) + "\n")
                proc.stdin.flush()
                ln = proc.stdout.readline()
                if not ln:
                    raise RuntimeError("tsan swg-serve EOF")
                return g.ev.loads_strict(ln)

            def must(obj):
                r = call(obj)
                if r.get("ok") is not True:
                    raise RuntimeError(f"tsan swg-serve failed: {r}")
                return r

            try:
                # TSan 1: hetero streams=1, prep_threads=4, max_tile=2, 3 hours (2 tiles: [h01,h02] + [h03],
                #         exercises parallel prep_grp + mat_grp, double-buffered overlap, BOTH 53 & 54 pts, MAT + SPECOUT)
                must({
                    "op": "load_stage21", "name": "ts_h1", "capsule": base_cap,
                    "heterogeneous_wlev": True, "streams": 1, "max_tile": 2, "prep_threads": 4,
                    "roi": {"qty": qty_kws},
                    "specout": {"points_file": union_loc, "freq_kind": "abs", "projid": projid, "projnr": projnr},
                })
                hrs3 = [make_hour_req(hours_meta[i], os.path.join(out_dir, f"h1_{hours_meta[i]['hour']}.mat"),
                                      os.path.join(out_dir, f"h1_{hours_meta[i]['hour']}.spec")) for i in range(3)]
                r1 = must({"op": "run_stage21", "name": "ts_h1", "hours": hrs3, "group_by_wlev": False})
                c1 = compare_12h(hours_meta[:3], out_dir, "h1")
                check("TSan.hetero_s1_pt4_3h_0bit_0byte", c1["ok"] and r1.get("outputs_written") == 6,
                      mat_diffs=c1["mat_bit_diffs"], spec_diffs=c1["spec_byte_diffs"])
                must({"op": "unload_stage21", "name": "ts_h1"})

                # TSan 2: hetero streams=2, prep_threads=2, 2 hours (h01 + h03 on 2 concurrent stream workers!)
                must({
                    "op": "load_stage21", "name": "ts_h2", "capsule": base_cap,
                    "heterogeneous_wlev": True, "streams": 2, "max_tile": 1, "prep_threads": 2,
                    "roi": {"qty": qty_kws},
                    "specout": {"points_file": union_loc, "freq_kind": "abs", "projid": projid, "projnr": projnr},
                })
                hm_pair = [hours_meta[0], hours_meta[2]]
                hrs2b = [make_hour_req(m, os.path.join(out_dir, f"h2_{m['hour']}.mat"),
                                       os.path.join(out_dir, f"h2_{m['hour']}.spec")) for m in hm_pair]
                r2 = must({"op": "run_stage21", "name": "ts_h2", "hours": hrs2b, "group_by_wlev": False})
                c2 = compare_12h(hm_pair, out_dir, "h2")
                check("TSan.hetero_s2_pt2_2h_0bit_0byte", c2["ok"] and r2.get("outputs_written") == 4,
                      mat_diffs=c2["mat_bit_diffs"], spec_diffs=c2["spec_byte_diffs"])
                must({"op": "unload_stage21", "name": "ts_h2"})

                # TSan 3: legacy hetero=False streams=2 + specout_out-only
                must({
                    "op": "load_stage21", "name": "ts_leg", "capsule": base_cap,
                    "heterogeneous_wlev": False, "streams": 2, "max_tile": 1, "prep_threads": 2,
                    "roi": {"qty": qty_kws},
                    "specout": {"points_file": union_loc, "freq_kind": "abs", "projid": projid, "projnr": projnr},
                })
                p_so0 = os.path.join(out_dir, "leg_h0.spec")
                p_so2 = os.path.join(out_dir, "leg_h2.spec")
                r3 = must({"op": "run_stage21", "name": "ts_leg", "group_by_wlev": False,
                           "hours": [make_hour_req(hours_meta[0], None, p_so0),
                                     make_hour_req(hours_meta[2], None, p_so2, use_hour_loc=False)]})
                _, _, sd0, _ = pp.compare_specout_bytes(p_so0, hours_meta[0]["ref_spec"])
                _, _, sd2, _ = pp.compare_specout_bytes(p_so2, hours_meta[2]["ref_spec"])
                check("TSan.legacy_s2_specout_only_0byte", r3.get("outputs_written") == 2 and sd0 == 0 and sd2 == 0)
                must({"op": "unload_stage21", "name": "ts_leg"})

                # TSan 4 (A4): Reversed-WLEV multi-failure on hetero streams=2 (exercises concurrent best_err_hour!)
                ovf_ts = os.path.join(out_dir, "ts_ovf_wind.f32")
                with open(ovf_ts, "wb") as f:
                    f.write(struct.pack("<1260f", *([1e38] * 1260)))
                tb, tc = g.crc32_file(ovf_ts)
                ovf_w = {"format": "inpgrid", "path": ovf_ts, "bytes": tb, "crc32": tc}
                must({
                    "op": "load_stage21", "name": "ts_a4", "capsule": base_cap,
                    "heterogeneous_wlev": True, "streams": 2, "max_tile": 1, "prep_threads": 2,
                    "roi": {"qty": qty_kws},
                    "specout": {"points_file": union_loc, "freq_kind": "abs", "projid": projid, "projnr": projnr},
                })
                ts_a4_m0 = os.path.join(out_dir, "ts_a4_h0.mat")
                ts_a4_s0 = os.path.join(out_dir, "ts_a4_h0.spec")
                ts_a4_m1 = os.path.join(out_dir, "ts_a4_h1.mat")
                ts_a4_s1 = os.path.join(out_dir, "ts_a4_h1.spec")
                r_a4 = call({
                    "op": "run_stage21", "name": "ts_a4", "group_by_wlev": True,
                    "hours": [
                        make_hour_req(hours_meta[0], ts_a4_m0, ts_a4_s0, wind_override=ovf_w),
                        make_hour_req(hours_meta[1], ts_a4_m1, ts_a4_s1, wind_override=ovf_w),
                    ],
                })
                fa4 = r_a4.get("failure") or {}
                check("TSan.a4_reversed_wlev_s2_reports_hour0_zero_publish",
                      r_a4.get("ok") is False and r_a4.get("outputs_written") == 0 and
                      fa4.get("hour_indices") == [0] and fa4.get("tile_id") == 1 and
                      fa4.get("code") == "non_finite" and
                      all(not os.path.exists(p) for p in (ts_a4_m0, ts_a4_s0, ts_a4_m1, ts_a4_s1)),
                      tile_id=fa4.get("tile_id"), hour_indices=fa4.get("hour_indices"), code=fa4.get("code"))
                must({"op": "unload_stage21", "name": "ts_a4"})

                must({"op": "shutdown"})
            finally:
                proc.stdin.close()
                rc_p = proc.wait(timeout=60)
                err_f.close()
            stderr_txt = open(stderr_log, "r", encoding="utf-8", errors="replace").read()
            has_tsan_warn = ("ThreadSanitizer" in stderr_txt or "WARNING:" in stderr_txt or "FATAL:" in stderr_txt)
            check("TSan.zero_warnings_clean_exit", rc_p == 0 and not has_tsan_warn,
                  rc=rc_p, stderr_tail=stderr_txt[-400:])
        else:
            srv = g.ServeClient(serve_exe, [work], backend="cpu")
            try:
                # Full 12-hour Tenerife parent on CPU backend (heterogeneous_wlev=True, inpgrid, MAT + SPECOUT)
                ld_c = srv.must({
                    "op": "load_stage21", "name": "cpu12", "capsule": base_cap,
                    "heterogeneous_wlev": True, "max_tile": 4, "prep_threads": 4,
                    "roi": {"qty": qty_kws},
                    "specout": {"points_file": union_loc, "freq_kind": "abs", "projid": projid, "projnr": projnr},
                })
                check("CPU.load_echo",
                      ld_c.get("specout_points") == 54 and ld_c.get("specout_freq_kind") == "abs" and
                      ld_c.get("specout_bytes_device") == 0)
                hrs12 = [make_hour_req(m, os.path.join(out_dir, f"c_{m['hour']}.mat"),
                                       os.path.join(out_dir, f"c_{m['hour']}.spec")) for m in hours_meta]
                rn_c = srv.must({"op": "run_stage21", "name": "cpu12", "hours": hrs12, "job": "cpu12"})
                cmp_c = compare_12h(hours_meta, out_dir, "c")
                check("CPU.12h_0bit_mat_0byte_spec",
                      cmp_c["ok"] and rn_c.get("outputs_written") == 24 and float(rn_c.get("specout_us", 0.0)) > 0.0,
                      mat_floats=cmp_c["mat_floats"], mat_diffs=cmp_c["mat_bit_diffs"],
                      spec_bytes=cmp_c["spec_bytes"], spec_diffs=cmp_c["spec_byte_diffs"], bad=cmp_c["bad"])
                srv.must({"op": "unload_stage21", "name": "cpu12"})

                # CPU REL frequency check (specout_out-only)
                srv.must({
                    "op": "load_stage21", "name": "cpu_rel", "capsule": base_cap,
                    "heterogeneous_wlev": True, "max_tile": 2, "prep_threads": 2,
                    "roi": {"qty": qty_kws},
                    "specout": {"points_file": union_loc, "freq_kind": "rel", "projid": projid, "projnr": projnr},
                })
                p_r0 = os.path.join(out_dir, "cpu_rel_h01.spec")
                p_r2 = os.path.join(out_dir, "cpu_rel_h03.spec")
                r_rel = srv.must({"op": "run_stage21", "name": "cpu_rel",
                                  "hours": [make_hour_req(hours_meta[0], None, p_r0),
                                            make_hour_req(hours_meta[2], None, p_r2, use_hour_loc=False)]})
                _, _, sd0, _ = pp.compare_specout_bytes(p_r0, kit["rel_refs"][hours_meta[0]["hour"]])
                _, _, sd2, _ = pp.compare_specout_bytes(p_r2, kit["rel_refs"][hours_meta[2]["hour"]])
                check("CPU.rel_specout_only_0byte_diffs", r_rel.get("outputs_written") == 2 and sd0 == 0 and sd2 == 0)
                srv.must({"op": "unload_stage21", "name": "cpu_rel"})
            finally:
                rc_s = srv.close()
                check("CPU.serve_clean_exit", g.ev.rc_ok(rc_s), rc=rc_s)
    finally:
        cust_after = pp._check_post_custody(pkg_root, custody_before, pkg_sums_sha, "run-cpu")
        check("custody.canairy_real_pkg_813_intact",
              cust_after["files_ok"] == custody_before["files_checked"] and
              cust_after["sha256sums_sha256"] == pkg_sums_sha,
              files=cust_after["files_ok"])

    expected_cpu = 6 if is_tsan else 5
    n_pass = sum(1 for c in checks if c["pass"] is True)
    rep = {
        "gate": "stage21_parent_serve_tsan" if is_tsan else "stage21_parent_serve_cpu",
        "pass": (len(checks) == expected_cpu and n_pass == expected_cpu),
        "passed": n_pass,
        "total": len(checks),
        "expected_total": expected_cpu,
        "checks": checks,
    }
    pp._atomic_write_bytes_excl(out_json, (json.dumps(rep, indent=1) + "\n").encode("utf-8"))
    print(json.dumps({"gate": rep["gate"], "pass": rep["pass"], "passed": n_pass, "total": len(checks)}, indent=1),
          flush=True)
    return 0 if rep["pass"] else 1


def _make_standalone_selftest_fixture(tmp_root, serial_exe):
    """Build a tiny, 100% custody-valid temp work + build tree against the REAL pinned pkg & serial (0 CMake, <1s)."""
    build = os.path.join(tmp_root, "std_build")
    work = os.path.join(tmp_root, "std_work")
    os.makedirs(os.path.join(build, "host"), exist_ok=True)
    os.makedirs(os.path.join(build, "val", "host"), exist_ok=True)
    for rel_p in ("swg-serve", "swg-serve_prod", "swg-serve_val", "swg-serve_fault",
                  os.path.join("host", "swangpu"), os.path.join("val", "host", "swangpu")):
        dst = os.path.join(build, rel_p)
        open(dst, "wb").write(f"#!/bin/sh\n# stub {rel_p}\nexit 0\n".encode("ascii"))
        os.chmod(dst, 0o755)

    serial_abs = _require_executable(serial_exe, "serial oracle")
    serial_sha = g.ev.sha256_file(serial_abs)
    if serial_sha != g.pinned_sha():
        raise pp.CustodyError(f"serial oracle SHA-256 mismatch: {serial_sha} != {g.pinned_sha()}")
    val_exe = os.path.join(build, "val", "host", "swangpu")
    val_sha = g.ev.sha256_file(val_exe)

    pkg_root, pdir, hours, custody_before = pp.pkg_parents(None, None)
    pkg_sums_sha = custody_before["sha256sums_sha256"]
    shared = os.path.join(pdir, "shared_parent")
    for sub in ("ser", "ser_rel", "caps", "winds", "spcs", "locs"):
        os.makedirs(os.path.join(work, sub), exist_ok=True)

    base_cap = os.path.join(work, "caps", "parent_base.0001.swgc")
    meta = []
    proj_pair = None
    for i, h in enumerate(hours):
        src = os.path.join(pdir, h)
        deck = open(os.path.join(src, "INPUT"), "r", encoding="ascii").read()
        pp.validate_parent_deck(deck)
        pj = pp.parse_proj_from_deck(deck)
        if proj_pair is None:
            proj_pair = pj

        spc_dir = os.path.join(work, "spcs", h)
        os.makedirs(spc_dir, exist_ok=True)
        spcs = []
        for ed in pp.EDGES:
            dp = os.path.join(spc_dir, f"edge-{ed}.spec")
            pp._copy_regular_file(os.path.join(src, f"edge-{ed}.spec"), dp, dst_root=work)
            _, crc = g.crc32_file(dp)
            spcs.append({"path": dp, "crc32": crc})

        loc_dst = os.path.join(work, "locs", f"{h}_takeoffs.loc")
        pp._copy_regular_file(os.path.join(src, "takeoffs.loc"), loc_dst, dst_root=work)

        w_raw = pp.parse_wind_dat_to_inpgrid_f32(os.path.join(src, "wind.dat"))
        w_dst = os.path.join(work, "winds", f"{h}_inpgrid.f32")
        pp._atomic_write_bytes_excl(w_dst, w_raw, root_dir=work)
        wb, wc = g.crc32_file(w_dst)

        rd = os.path.join(work, "ser", h)
        os.makedirs(rd, exist_ok=True)
        pp._atomic_write_bytes_excl(os.path.join(rd, "parent.mat"), f"MAT_SYNTH_{h}\n".encode("ascii"), root_dir=work)
        pp._atomic_write_bytes_excl(os.path.join(rd, "takeoffs.spec"), f"SPEC_SYNTH_{h}\n".encode("ascii"), root_dir=work)
        inp_fp = pp.hour_input_fingerprint(src, shared, deck, serial_sha, pkg_sums_sha)
        pp.write_parent_mat_custody(work, rd, inp_fp, serial_sha, pkg_sums_sha)

        if i in (0, 2):
            deck_rel = make_rel_deck(deck)
            rd_rel = os.path.join(work, "ser_rel", h)
            os.makedirs(rd_rel, exist_ok=True)
            pp._atomic_write_bytes_excl(os.path.join(rd_rel, "parent.mat"), f"MAT_REL_{h}\n".encode("ascii"), root_dir=work)
            pp._atomic_write_bytes_excl(os.path.join(rd_rel, "takeoffs.spec"), f"SPEC_REL_{h}\n".encode("ascii"), root_dir=work)
            rel_fp = pp.hour_input_fingerprint(src, shared, deck_rel, serial_sha, pkg_sums_sha)
            pp.write_parent_mat_custody(work, rd_rel, rel_fp, serial_sha, pkg_sums_sha)

        if i == 0:
            pp._atomic_write_bytes_excl(base_cap, b"SWGCAPS1_SYNTH_SELFTEST\n", root_dir=work)
            base_fp = pp.hour_input_fingerprint(src, shared, deck, val_sha, pkg_sums_sha)
            pp.write_derived_custody(work, base_cap, "base_capsule", base_fp, val_sha, pkg_sums_sha, pp._base_cap_opts(h))

        meta.append({
            "hour": h,
            "wlev_text": pp.set_level(deck),
            "src": src,
            "loc_path": loc_dst,
            "wind_inpgrid": {"format": "inpgrid", "path": w_dst, "bytes": wb, "crc32": wc},
            "spcs": spcs,
            "ref_mat": os.path.join(rd, "parent.mat"),
            "ref_spec": os.path.join(rd, "takeoffs.spec"),
        })

    union_txt = pp.build_union_takeoffs_loc([m["src"] for m in meta])
    union_loc = os.path.join(work, "locs", "union_takeoffs.loc")
    pp._atomic_write_text(work, union_loc, union_txt, encoding="ascii")
    union_lines = [ln.strip() for ln in union_txt.splitlines() if ln.strip()]
    union_xy = [[float(ln.split()[0]), float(ln.split()[1])] for ln in union_lines]
    union_map = {(round(x, 10), round(y, 10)): idx for idx, (x, y) in enumerate(union_xy)}
    h0_lines = [ln.strip() for ln in open(meta[0]["loc_path"], "r", encoding="ascii") if ln.strip()]
    h0_indices = [union_map[(round(float(ln.split()[0]), 10), round(float(ln.split()[1]), 10))] for ln in h0_lines]

    kit_payload = {
        "pkg_root": pkg_root,
        "pkg_sums_sha256": pkg_sums_sha,
        "kit_realpath": os.path.realpath(work),
        "serial_sha256": serial_sha,
        "val_exe_sha256": val_sha,
        "base_capsule": base_cap,
        "base_capsule_sha256": g.ev.sha256_file(base_cap),
        "union_loc": union_loc,
        "union_loc_sha256": g.ev.sha256_file(union_loc),
        "union_xy": union_xy,
        "h0_indices": h0_indices,
        "projid": proj_pair[0],
        "projnr": proj_pair[1],
        "hours": meta,
        "rel_refs": {
            hours[0]: os.path.join(work, "ser_rel", hours[0], "takeoffs.spec"),
            hours[2]: os.path.join(work, "ser_rel", hours[2], "takeoffs.spec"),
        },
        "custody_files_checked": custody_before["files_checked"],
    }
    pp._atomic_write_text(work, os.path.join(work, "kit.json"), json.dumps(kit_payload, indent=1) + "\n")
    return work, build


def selftest_cmd(a):
    """End-to-end A1/A2/A3 fail-closed negative self-tests (CPU-only, fast; works standalone OR with --work/--build)."""
    serial_exe = os.path.abspath(a.serial_exe)
    out_json = os.path.abspath(a.out) if a.out else None
    script = os.path.abspath(__file__)
    standalone_tmp = None

    if (a.work is None) != (a.build is None):
        sys.stderr.write("ERROR: selftest requires both --work and --build, or neither (standalone mode)\n")
        return 1

    cand_pkg = os.path.abspath(pp.default_pkg_root()) if os.environ.get("SWG_DATA") else None
    try:
        if a.work is not None:
            work = os.path.abspath(a.work)
            build = os.path.abspath(a.build)
        else:
            standalone_tmp = tempfile.mkdtemp(prefix="swg_s21_pserve_std_")
            work, build = _make_standalone_selftest_fixture(standalone_tmp, serial_exe)

        selftest_prot_files = [
            serial_exe,
            os.path.join(build, "swg-serve"),
            os.path.join(build, "swg-serve_prod"),
            os.path.join(build, "swg-serve_val"),
            os.path.join(build, "swg-serve_fault"),
            os.path.join(build, "host", "swangpu"),
            os.path.join(build, "val", "host", "swangpu"),
            script,
        ]
        # A3: Validate --out BEFORE checking kit or doing any work!
        if out_json is not None:
            out_json = _validate_out_dest(out_json, pkg_root=cand_pkg, work=work, build=build,
                                          protected_files=selftest_prot_files)
        bins_live = _require_gpu_binaries(build)
        kit_live = verify_and_reconstruct_kit(work, serial_exe, val_exe=bins_live["val_exe"])
        pkg_root = kit_live["pkg_root"]
        if out_json is not None:
            out_json = _validate_out_dest(out_json, pkg_root=pkg_root, work=work, build=build,
                                          protected_files=selftest_prot_files)
    except pp.CustodyError as exc:
        if standalone_tmp:
            shutil.rmtree(standalone_tmp, ignore_errors=True)
        sys.stderr.write(f"ERROR: selftest custody/precondition failed without writing --out: {exc}\n")
        return 1

    val_live = bins_live["val_exe"]
    checks = []

    def check(name, cond, **kw):
        rec = {"name": name, "pass": bool(cond)}
        if kw:
            rec.update(kw)
        checks.append(rec)
        print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f" {kw}" if not cond else ""), flush=True)

    def run_self(*args):
        p = subprocess.run([sys.executable, "-I", "-B", script, *args],
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=120)
        return p.returncode, p.stdout, p.stderr

    tmp = tempfile.mkdtemp(prefix="swg_s21_pserve_st_")
    try:
        # ---- A3: Missing kit MUST NOT delete existing sentinel at --out (BOTH run-gpu and run-cpu)
        sent_gpu = os.path.join(tmp, "sentinel_gpu.json")
        sent_cpu = os.path.join(tmp, "sentinel_cpu.json")
        b_gpu = b"SENTINEL_A3_GPU_MUST_SURVIVE\n"
        b_cpu = b"SENTINEL_A3_CPU_MUST_SURVIVE\n"
        open(sent_gpu, "wb").write(b_gpu)
        open(sent_cpu, "wb").write(b_cpu)
        missing_work = os.path.join(tmp, "no_such_work_dir")
        rc_g, _, err_g = run_self("run-gpu", "--work", missing_work, "--build", build, "--out", sent_gpu,
                                  "--serial-exe", serial_exe)
        check("A3.gpu_missing_kit_preserves_sentinel",
              rc_g != 0 and os.path.isfile(sent_gpu) and open(sent_gpu, "rb").read() == b_gpu,
              rc=rc_g, err=err_g.strip()[:160])
        rc_c, _, err_c = run_self("run-cpu", "--work", missing_work, "--serve-exe", bins_live["serve_rel"],
                                  "--val-exe", val_live, "--out", sent_cpu, "--serial-exe", serial_exe)
        check("A3.cpu_missing_kit_preserves_sentinel",
              rc_c != 0 and os.path.isfile(sent_cpu) and open(sent_cpu, "rb").read() == b_cpu,
              rc=rc_c, err=err_c.strip()[:160])

        # A3: --out inside work or inside frozen pkg_root refused without touching target
        rc_inw, _, err_inw = run_self("run-cpu", "--work", work, "--serve-exe", bins_live["serve_rel"],
                                      "--val-exe", val_live, "--out", os.path.join(work, "kit.json"),
                                      "--serial-exe", serial_exe)
        check("A3.refuse_out_inside_work", rc_inw != 0 and os.path.isfile(os.path.join(work, "kit.json")),
              rc=rc_inw, err=err_inw.strip()[:160])
        rc_inp, _, err_inp = run_self("run-cpu", "--work", work, "--serve-exe", bins_live["serve_rel"],
                                      "--val-exe", val_live, "--out", os.path.join(pkg_root, "SHA256SUMS"),
                                      "--serial-exe", serial_exe)
        check("A3.refuse_out_inside_pkg_root", rc_inp != 0 and os.path.isfile(os.path.join(pkg_root, "SHA256SUMS")),
              rc=rc_inp, err=err_inp.strip()[:160])

        # A3 (Pass-2 valid-kit executable & build-root alias negatives on EVERY entry point!)
        disp_ser_dir = os.path.join(tmp, "disp_serial")
        os.makedirs(disp_ser_dir, exist_ok=True)
        disp_serial = os.path.join(disp_ser_dir, "swan.exe")
        shutil.copy2(serial_exe, disp_serial)
        os.chmod(disp_serial, 0o755)
        disp_ser_sha = g.ev.sha256_file(disp_serial)
        disp_ser_ino = (os.lstat(disp_serial).st_dev, os.lstat(disp_serial).st_ino)

        def serial_copy_intact():
            st = os.lstat(disp_serial)
            return (st.st_dev, st.st_ino) == disp_ser_ino and g.ev.sha256_file(disp_serial) == disp_ser_sha

        rc_as_cpu, _, err_as_cpu = run_self("run-cpu", "--work", work, "--serve-exe", bins_live["serve_rel"],
                                            "--val-exe", val_live, "--serial-exe", disp_serial, "--out", disp_serial)
        check("A3.cpu_valid_kit_refuse_out_eq_serial_copy",
              rc_as_cpu != 0 and serial_copy_intact(), rc=rc_as_cpu, err=err_as_cpu.strip()[:160])

        rc_as_tsan, _, err_as_tsan = run_self("run-cpu", "--tsan", "--work", work, "--serve-exe", bins_live["serve_rel"],
                                              "--val-exe", val_live, "--serial-exe", disp_serial, "--out", disp_serial)
        check("A3.tsan_valid_kit_refuse_out_eq_serial_copy",
              rc_as_tsan != 0 and serial_copy_intact(), rc=rc_as_tsan, err=err_as_tsan.strip()[:160])

        rc_as_gpu, _, err_as_gpu = run_self("run-gpu", "--work", work, "--build", build,
                                            "--serial-exe", disp_serial, "--out", disp_serial)
        check("A3.gpu_valid_kit_refuse_out_eq_serial_copy",
              rc_as_gpu != 0 and serial_copy_intact(), rc=rc_as_gpu, err=err_as_gpu.strip()[:160])

        rc_as_st, _, err_as_st = run_self("selftest", "--work", work, "--build", build,
                                          "--serial-exe", disp_serial, "--out", disp_serial)
        check("A3.selftest_valid_kit_refuse_out_eq_serial_copy",
              rc_as_st != 0 and serial_copy_intact(), rc=rc_as_st, err=err_as_st.strip()[:160])

        # Hardlink to disposable serial_exe refused by inode check
        hl_dir = os.path.join(tmp, "hl_dir")
        os.makedirs(hl_dir, exist_ok=True)
        hl_serial = os.path.join(hl_dir, "hl_out.json")
        os.link(disp_serial, hl_serial)
        rc_hl, _, err_hl = run_self("run-cpu", "--work", work, "--serve-exe", bins_live["serve_rel"],
                                    "--val-exe", val_live, "--serial-exe", disp_serial, "--out", hl_serial)
        check("A3.cpu_valid_kit_refuse_hardlink_to_serial_copy",
              rc_hl != 0 and serial_copy_intact(), rc=rc_hl, err=err_hl.strip()[:160])
        os.unlink(hl_serial)

        # Disposable copy of val_exe as BOTH --val-exe and --out refused without touching val_exe copy
        disp_val_dir = os.path.join(tmp, "disp_val")
        os.makedirs(disp_val_dir, exist_ok=True)
        disp_val = os.path.join(disp_val_dir, "swangpu")
        shutil.copy2(val_live, disp_val)
        os.chmod(disp_val, 0o755)
        disp_val_sha = g.ev.sha256_file(disp_val)
        rc_av, _, err_av = run_self("run-cpu", "--work", work, "--serve-exe", bins_live["serve_rel"],
                                    "--val-exe", disp_val, "--serial-exe", serial_exe, "--out", disp_val)
        check("A3.cpu_valid_kit_refuse_out_eq_val_exe_copy",
              rc_av != 0 and g.ev.sha256_file(disp_val) == disp_val_sha, rc=rc_av, err=err_av.strip()[:160])

        # --out == --serve-exe and --out inside CPU build dir refused without modifying build dir
        srv_sha_before = g.ev.sha256_file(bins_live["serve_rel"])
        rc_asrv, _, err_asrv = run_self("run-cpu", "--work", work, "--serve-exe", bins_live["serve_rel"],
                                        "--val-exe", val_live, "--serial-exe", serial_exe, "--out", bins_live["serve_rel"])
        check("A3.cpu_valid_kit_refuse_out_eq_serve_exe",
              rc_asrv != 0 and g.ev.sha256_file(bins_live["serve_rel"]) == srv_sha_before,
              rc=rc_asrv, err=err_asrv.strip()[:160])

        in_cpu_bld = os.path.join(os.path.dirname(bins_live["serve_rel"]), "a3_must_not_create.json")
        rc_cbld, _, err_cbld = run_self("run-cpu", "--work", work, "--serve-exe", bins_live["serve_rel"],
                                        "--val-exe", val_live, "--serial-exe", serial_exe, "--out", in_cpu_bld)
        check("A3.cpu_valid_kit_refuse_out_inside_cpu_build_dir",
              rc_cbld != 0 and not os.path.exists(in_cpu_bld), rc=rc_cbld, err=err_cbld.strip()[:160])

        # ---- A2: Missing swg-serve_prod, swg-serve_val, swg-serve_fault each fail closed (never silently skipped!)
        for drop_bin in ("swg-serve_prod", "swg-serve_val", "swg-serve_fault"):
            bdir = os.path.join(tmp, f"bld_no_{drop_bin}")
            os.makedirs(os.path.join(bdir, "host"), exist_ok=True)
            os.makedirs(os.path.join(bdir, "val", "host"), exist_ok=True)
            for rel_p in ("swg-serve", "swg-serve_prod", "swg-serve_val", "swg-serve_fault",
                          os.path.join("host", "swangpu"), os.path.join("val", "host", "swangpu")):
                if rel_p == drop_bin:
                    continue
                dst = os.path.join(bdir, rel_p)
                open(dst, "wb").write(b"#!/bin/sh\nexit 0\n")
                os.chmod(dst, 0o755)
            out_a2 = os.path.join(tmp, f"out_no_{drop_bin}.json")
            rc_m, _, err_m = run_self("run-gpu", "--work", work, "--build", bdir, "--out", out_a2,
                                      "--serial-exe", serial_exe)
            check(f"A2.refuse_missing_{drop_bin}",
                  rc_m != 0 and drop_bin in err_m and not os.path.exists(out_a2),
                  rc=rc_m, err=err_m.strip()[:180])

        # ---- A1: Copy staged kit (base_capsule + inputs + oracles only; clean each clone right after use!)
        def clone_work(tag):
            dst = os.path.join(tmp, f"work_{tag}")
            os.makedirs(os.path.join(dst, "caps"), exist_ok=True)
            shutil.copy2(os.path.join(work, "kit.json"), os.path.join(dst, "kit.json"))
            for fn in ("parent_base.0001.swgc", "parent_base.0001.swgc.custody.json"):
                shutil.copy2(os.path.join(work, "caps", fn), os.path.join(dst, "caps", fn))
            for sub in ("ser", "ser_rel", "winds", "spcs", "locs"):
                shutil.copytree(os.path.join(work, sub), os.path.join(dst, sub))
            kd = g.ev.load_strict(os.path.join(dst, "kit.json"))
            def reb(p):
                return os.path.join(dst, os.path.relpath(p, work))
            kd["kit_realpath"] = os.path.realpath(dst)
            kd["base_capsule"] = reb(kd["base_capsule"])
            kd["union_loc"] = reb(kd["union_loc"])
            kd["rel_refs"] = {k: reb(v) for k, v in kd["rel_refs"].items()}
            for hm in kd["hours"]:
                hm["loc_path"] = reb(hm["loc_path"])
                hm["ref_mat"] = reb(hm["ref_mat"])
                hm["ref_spec"] = reb(hm["ref_spec"])
                hm["wind_inpgrid"]["path"] = reb(hm["wind_inpgrid"]["path"])
                for sp in hm["spcs"]:
                    sp["path"] = reb(sp["path"])
            pp._atomic_write_text(dst, os.path.join(dst, "kit.json"), json.dumps(kd, indent=1) + "\n")
            return dst, kd

        # Sanity: unmutated clone passes verify_and_reconstruct_kit!
        w_ok, _ = clone_work("clean")
        try:
            try:
                verify_and_reconstruct_kit(w_ok, serial_exe, val_exe=val_live)
                clone_ok = True
            except pp.CustodyError:
                clone_ok = False
            check("A1.clean_clone_verifies", clone_ok)
        finally:
            shutil.rmtree(w_ok, ignore_errors=True)

        # A1 (Pass-2 CPU live val_exe requirement): missing --val-exe flag & nonexistent --val-exe fail closed
        out_nval = os.path.join(tmp, "out_no_val_flag.json")
        rc_nvf, _, err_nvf = run_self("run-cpu", "--work", work, "--serve-exe", bins_live["serve_rel"],
                                      "--out", out_nval, "--serial-exe", serial_exe)
        check("A1.cpu_requires_val_exe_flag", rc_nvf != 0 and not os.path.exists(out_nval),
              rc=rc_nvf, err=err_nvf.strip()[:160])

        rc_nvm, _, err_nvm = run_self("run-cpu", "--work", work, "--serve-exe", bins_live["serve_rel"],
                                      "--val-exe", os.path.join(tmp, "missing_val_swangpu"),
                                      "--out", out_nval, "--serial-exe", serial_exe)
        check("A1.cpu_refuse_missing_val_exe", rc_nvm != 0 and not os.path.exists(out_nval),
              rc=rc_nvm, err=err_nvm.strip()[:160])

        # A1 (Pass-2 critic's EXACT CPU attack): zero val_exe_sha256 in kit.json AND base capsule sidecar +
        # recompute input_fingerprint -> run-cpu MUST refuse against live val_exe!
        w_zval, kd_zv = clone_work("zero_val_sha")
        try:
            zero64 = "0" * 64
            kd_zv["val_exe_sha256"] = zero64
            pp._atomic_write_text(w_zval, os.path.join(w_zval, "kit.json"), json.dumps(kd_zv, indent=1) + "\n")
            bc_cus = pp.derived_custody_path(kd_zv["base_capsule"])
            bcrec = g.ev.load_strict(bc_cus)
            src0 = kit_live["hours"][0]["src"]
            deck0 = open(os.path.join(src0, "INPUT"), "r", encoding="ascii").read()
            bcrec["val_exe_sha256"] = zero64
            bcrec["input_fingerprint"] = pp.hour_input_fingerprint(src0, kit_live["shared"], deck0, zero64,
                                                                   kit_live["pkg_sums_sha"])
            pp._atomic_write_text(w_zval, bc_cus, json.dumps(bcrec, indent=1) + "\n")
            out_zv = os.path.join(tmp, "out_zero_val.json")
            rc_zv, _, err_zv = run_self("run-cpu", "--work", w_zval, "--serve-exe", bins_live["serve_rel"],
                                        "--val-exe", val_live, "--out", out_zv, "--serial-exe", serial_exe)
            check("A1.cpu_refuse_zeroed_val_sha_and_recomputed_fp",
                  rc_zv != 0 and "SHA-256" in err_zv and not os.path.exists(out_zv),
                  rc=rc_zv, err=err_zv.strip()[:180])
        finally:
            shutil.rmtree(w_zval, ignore_errors=True)

        # Attack 1 (Pass-1 critic's exact exploit): keep h12's label, copy h11's other fields over h12 + zero serial_sha256
        w_sub1, kd1 = clone_work("sub_h12_zero_sha")
        try:
            h12_lbl = kd1["hours"][11]["hour"]
            kd1["hours"][11] = dict(kd1["hours"][10], hour=h12_lbl)
            kd1["serial_sha256"] = "0" * 64
            pp._atomic_write_text(w_sub1, os.path.join(w_sub1, "kit.json"), json.dumps(kd1, indent=1) + "\n")
            out_s1g = os.path.join(tmp, "out_sub1_gpu.json")
            out_s1c = os.path.join(tmp, "out_sub1_cpu.json")
            rc_s1g, _, err_s1g = run_self("run-gpu", "--work", w_sub1, "--build", build, "--out", out_s1g,
                                          "--serial-exe", serial_exe)
            rc_s1c, _, err_s1c = run_self("run-cpu", "--work", w_sub1, "--serve-exe", bins_live["serve_rel"],
                                          "--val-exe", val_live, "--out", out_s1c, "--serial-exe", serial_exe)
            check("A1.refuse_critic_substituted_h12_and_zero_serial_gpu",
                  rc_s1g != 0 and not os.path.exists(out_s1g), rc=rc_s1g, err=err_s1g.strip()[:180])
            check("A1.refuse_critic_substituted_h12_and_zero_serial_cpu",
                  rc_s1c != 0 and not os.path.exists(out_s1c), rc=rc_s1c, err=err_s1c.strip()[:180])
        finally:
            shutil.rmtree(w_sub1, ignore_errors=True)

        # Attack 2: Substituted h12 ONLY (serial_sha256 stays valid!)
        w_sub2, kd2 = clone_work("sub_h12_only")
        try:
            kd2["hours"][11] = dict(kd2["hours"][10], hour=kd2["hours"][11]["hour"])
            pp._atomic_write_text(w_sub2, os.path.join(w_sub2, "kit.json"), json.dumps(kd2, indent=1) + "\n")
            out_s2 = os.path.join(tmp, "out_sub2.json")
            rc_s2, _, err_s2 = run_self("run-cpu", "--work", w_sub2, "--serve-exe", bins_live["serve_rel"],
                                        "--val-exe", val_live, "--out", out_s2, "--serial-exe", serial_exe)
            check("A1.refuse_substituted_h12_valid_serial",
                  rc_s2 != 0 and not os.path.exists(out_s2), rc=rc_s2, err=err_s2.strip()[:180])
        finally:
            shutil.rmtree(w_sub2, ignore_errors=True)

        # Attack 3: Unsealed legacy MAT-only custody sidecar (drop takeoffs_spec_sha256)
        w_unseal, kd3 = clone_work("unsealed_spec")
        try:
            cus0 = pp.parent_mat_custody_path(os.path.join(w_unseal, "ser", kd3["hours"][0]["hour"]))
            crec = g.ev.load_strict(cus0)
            crec.pop("takeoffs_spec_sha256", None)
            pp._atomic_write_text(w_unseal, cus0, json.dumps(crec, indent=1) + "\n")
            out_s3 = os.path.join(tmp, "out_unseal.json")
            rc_s3, _, err_s3 = run_self("run-cpu", "--work", w_unseal, "--serve-exe", bins_live["serve_rel"],
                                        "--val-exe", val_live, "--out", out_s3, "--serial-exe", serial_exe)
            check("A1.refuse_unsealed_legacy_mat_only_custody",
                  rc_s3 != 0 and not os.path.exists(out_s3), rc=rc_s3, err=err_s3.strip()[:180])
        finally:
            shutil.rmtree(w_unseal, ignore_errors=True)

        # Attack 4: Hardlink/inode alias between h01 and h02 oracle takeoffs.spec
        w_alias, kd4 = clone_work("inode_alias")
        try:
            sp0 = os.path.join(w_alias, "ser", kd4["hours"][0]["hour"], "takeoffs.spec")
            sp1 = os.path.join(w_alias, "ser", kd4["hours"][1]["hour"], "takeoffs.spec")
            os.unlink(sp1)
            os.link(sp0, sp1)
            out_s4 = os.path.join(tmp, "out_alias.json")
            rc_s4, _, err_s4 = run_self("run-cpu", "--work", w_alias, "--serve-exe", bins_live["serve_rel"],
                                        "--val-exe", val_live, "--out", out_s4, "--serial-exe", serial_exe)
            check("A1.refuse_hardlink_inode_alias",
                  rc_s4 != 0 and not os.path.exists(out_s4), rc=rc_s4, err=err_s4.strip()[:180])
        finally:
            shutil.rmtree(w_alias, ignore_errors=True)

        # Attack 5: Tampered derived wind_inpgrid byte
        w_wind, kd5 = clone_work("tamper_wind")
        try:
            wp0 = kd5["hours"][0]["wind_inpgrid"]["path"]
            wb = bytearray(open(wp0, "rb").read())
            wb[0] ^= 0xFF
            open(wp0, "wb").write(wb)
            out_s5 = os.path.join(tmp, "out_wind.json")
            rc_s5, _, err_s5 = run_self("run-cpu", "--work", w_wind, "--serve-exe", bins_live["serve_rel"],
                                        "--val-exe", val_live, "--out", out_s5, "--serial-exe", serial_exe)
            check("A1.refuse_tampered_derived_wind_inpgrid",
                  rc_s5 != 0 and not os.path.exists(out_s5), rc=rc_s5, err=err_s5.strip()[:180])
        finally:
            shutil.rmtree(w_wind, ignore_errors=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        if standalone_tmp:
            shutil.rmtree(standalone_tmp, ignore_errors=True)

    EXPECTED_SELFTEST = 25
    n_pass = sum(1 for c in checks if c["pass"] is True)
    rep = {
        "gate": "stage21_parent_serve_selftest",
        "pass": (n_pass == EXPECTED_SELFTEST and len(checks) == EXPECTED_SELFTEST),
        "passed": n_pass,
        "total": len(checks),
        "expected_total": EXPECTED_SELFTEST,
        "checks": checks,
    }
    if out_json is not None:
        pp._atomic_write_bytes_excl(out_json, (json.dumps(rep, indent=1) + "\n").encode("utf-8"))
    print(json.dumps({"gate": rep["gate"], "pass": rep["pass"], "passed": n_pass, "total": len(checks),
                      "expected_total": EXPECTED_SELFTEST}, indent=1),
          flush=True)
    return 0 if rep["pass"] else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true",
                    help="Run standalone A1/A2/A3 fail-closed selftest (25 checks, CPU-only, no CMake/GPU)")
    sp = ap.add_subparsers(dest="cmd")

    p_st = sp.add_parser("stage")
    p_st.add_argument("--work", required=True)
    p_st.add_argument("--build", required=True)
    p_st.add_argument("--serial-exe", default=g.default_serial_exe())

    p_gpu = sp.add_parser("run-gpu")
    p_gpu.add_argument("--work", required=True)
    p_gpu.add_argument("--build", required=True)
    p_gpu.add_argument("--out", required=True)
    p_gpu.add_argument("--serial-exe", default=g.default_serial_exe())

    p_cpu = sp.add_parser("run-cpu")
    p_cpu.add_argument("--work", required=True)
    p_cpu.add_argument("--serve-exe", required=True)
    p_cpu.add_argument("--val-exe", required=True,
                       help="Required live capture executable (val/host/swangpu) hashed on disk before kit reconstruction")
    p_cpu.add_argument("--out", required=True)
    p_cpu.add_argument("--serial-exe", default=g.default_serial_exe())
    p_cpu.add_argument("--tsan", action="store_true")

    p_self = sp.add_parser("selftest")
    p_self.add_argument("--work", default=None)
    p_self.add_argument("--build", default=None)
    p_self.add_argument("--serial-exe", default=g.default_serial_exe())
    p_self.add_argument("--out", default=None)

    a = ap.parse_args()
    if a.selftest:
        if a.cmd is not None:
            ap.error("--selftest cannot be combined with a subcommand")
        return selftest_cmd(argparse.Namespace(work=None, build=None, serial_exe=g.default_serial_exe(), out=None))
    if a.cmd is None:
        ap.error("provide --selftest or a subcommand (stage, run-gpu, run-cpu, selftest)")
    if a.cmd == "stage":
        return stage_cmd(a)
    if a.cmd == "run-gpu":
        return run_gpu_cmd(a)
    if a.cmd == "selftest":
        return selftest_cmd(a)
    return run_cpu_cmd(a)


if __name__ == "__main__":
    sys.exit(main() or 0)
