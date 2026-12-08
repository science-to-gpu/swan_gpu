#!/usr/bin/env python3
"""Fixture and result mutations for the negative proofs of scripts/gate_m1b_math.sh (lane m1b-math).

Each mutation reproduces one false-PASS probe of the Astra pass-2 review; the gate runs the checkers on
the mutated copy and requires the exact failure. Nothing here touches the real fixtures: every command
writes a new file/directory.

  drop-sites  <src_dir> <dst_dir> <fn>:0x<off> [...]   capture dir without the records of these sites
  replay      <src.bin> <dst.bin> msc31|no_dcta        replay with header MSC=31 / without DCTA visits
  json        <src.json> <dst.json> <kind>             scorer negatives (see JSON_KINDS)
"""
import json
import os
import shutil
import struct
import sys

# Mirrors tests/math/har_replay_fmt.h (checked against the file size below).
HAR_HDR_BYTES = 8 * 4 + 12 * 4 + 32 * 4            # HarReplayHeader
HAR_REC_BYTES = 6 * 4 + 3 * 4 + 5 * 32 * 4 + 13 * 4  # HarVisitRec
HAR_HDR_MSC_OFF = 5 * 4
HAR_HDR_NVISITS_OFF = 6 * 4
HAR_REC_FLAGS_OFF = 5 * 4
HAR_FLAG_DCTA = 1 << 5
ARG_REC_BYTES = 16                                  # ArgRecF32: site_off, a, b, r


def drop_sites(src, dst, specs):
    drops = {}
    for spec in specs:
        fn, off = spec.split(":")
        if not off.startswith("0x"):
            raise SystemExit(f"bad site spec {spec!r}")
        drops.setdefault(fn, set()).add(int(off, 16))
    if os.path.exists(dst):
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    for fn, offs in drops.items():
        data = open(os.path.join(src, fn + ".bin"), "rb").read()
        if len(data) == 0 or len(data) % ARG_REC_BYTES:
            raise SystemExit(f"{fn}.bin: bad size {len(data)}")
        out = bytearray()
        removed = dict.fromkeys(offs, 0)
        for i in range(0, len(data), ARG_REC_BYTES):
            off = struct.unpack_from("<I", data, i)[0]
            if off in offs:
                removed[off] += 1
            else:
                out += data[i:i + ARG_REC_BYTES]
        for off, n in removed.items():
            if n == 0:
                raise SystemExit(f"{fn}@{off:#x}: no records to drop in {src} (mutation would be a no-op)")
            print(f"dropped {fn}@{off:#x}: {n} records")
        with open(os.path.join(dst, fn + ".bin"), "wb") as f:
            f.write(out)


def replay_mutate(src, dst, kind):
    b = bytearray(open(src, "rb").read())
    n = struct.unpack_from("<I", b, HAR_HDR_NVISITS_OFF)[0]
    if len(b) != HAR_HDR_BYTES + n * HAR_REC_BYTES:
        raise SystemExit(f"replay size {len(b)} does not match {n} visits (format drift?)")
    if kind == "msc31":
        if struct.unpack_from("<I", b, HAR_HDR_MSC_OFF)[0] != 32:
            raise SystemExit("replay MSC is not 32")
        struct.pack_into("<I", b, HAR_HDR_MSC_OFF, 31)
        print("header MSC 32 -> 31")
    elif kind == "no_dcta":
        cleared = 0
        for i in range(n):
            o = HAR_HDR_BYTES + i * HAR_REC_BYTES + HAR_REC_FLAGS_OFF
            fl = struct.unpack_from("<I", b, o)[0]
            if fl & HAR_FLAG_DCTA:
                struct.pack_into("<I", b, o, fl & ~HAR_FLAG_DCTA)
                cleared += 1
        if cleared == 0:
            raise SystemExit("no DCTA visit to clear (mutation would be a no-op)")
        print(f"cleared DCTA flag on {cleared} visits")
    else:
        raise SystemExit(f"unknown replay mutation {kind!r}")
    with open(dst, "wb") as f:
        f.write(b)


def _j_bench_flat_mismatch(j):
    j["haringvliet_slice"]["B1"]["fid_wcap_flat_full_vs_serial"]["mismatches"] = 622304


def _j_bench_flat_missing(j):
    for b in ("B1", "B8"):
        del j["haringvliet_slice"][b]["fid_wcap_flat_full_vs_serial"]
        del j["haringvliet_slice"][b]["fid_wcap_flat_frozenP_vs_serial"]


def _j_bench_flat_differs(j):
    j["haringvliet_slice"]["B8"]["fid_wcap_flat_frozenP_vs_serial"]["max_ulp"] += 1


def _j_bench_no_dcta(j):
    j["replay_real_haringvliet"]["dcta_active"] = 0
    for b in ("B1", "B8"):
        s = j["haringvliet_slice"][b]
        s["fid_combined_per_pt_vs_serial"]["count"] -= s["fid_dcta_vs_serial"]["count"]
        s["fid_dcta_vs_serial"]["count"] = 0


def _j_bench_msc31(j):
    j["replay_real_haringvliet"]["msc"] = 31


def _j_acc_drop_can_ccfeb(j):
    del j["recorded_site_counts_by_deck"]["can"]["powf"]["0xccfeb"]


def _j_acc_drop_har_e3ef6(j):
    del j["recorded_site_counts_by_deck"]["har"]["powf"]["0xe3ef6"]


def _j_acc_drop_requirement(j):
    j["deck_site_requirements"] = [r for r in j["deck_site_requirements"] if ":powf:0xe3ef6:" not in r]


JSON_KINDS = {
    "bench_flat_mismatch": _j_bench_flat_mismatch,    # flat-residual WCAP wrong vs serial
    "bench_flat_missing": _j_bench_flat_missing,      # flat-residual WCAP never compared
    "bench_flat_differs": _j_bench_flat_differs,      # flat summary != level-scheduled summary
    "bench_no_dcta": _j_bench_no_dcta,                # replay group without visits
    "bench_msc31": _j_bench_msc31,                    # replay with another MSC
    "acc_drop_can_ccfeb": _j_acc_drop_can_ccfeb,      # Canairy lost a hot SWCAP powf site
    "acc_drop_har_e3ef6": _j_acc_drop_har_e3ef6,      # Haringvliet lost the second hot powf site
    "acc_drop_requirement": _j_acc_drop_requirement,  # the checker was run without a requirement
}


def json_mutate(src, dst, kind):
    if kind not in JSON_KINDS:
        raise SystemExit(f"unknown json mutation {kind!r}")
    j = json.load(open(src))
    before = json.dumps(j, sort_keys=True)
    JSON_KINDS[kind](j)
    if json.dumps(j, sort_keys=True) == before:
        raise SystemExit(f"json mutation {kind} was a no-op")
    with open(dst, "w") as f:
        json.dump(j, f, indent=2)


def main(argv):
    if len(argv) >= 5 and argv[1] == "drop-sites":
        drop_sites(argv[2], argv[3], argv[4:])
    elif len(argv) == 5 and argv[1] == "replay":
        replay_mutate(argv[2], argv[3], argv[4])
    elif len(argv) == 5 and argv[1] == "json":
        json_mutate(argv[2], argv[3], argv[4])
    else:
        sys.stderr.write(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
