#!/usr/bin/env python3
"""Branch witnesses for the two single-parent main hotfixes (lane m2-promote-judge-fix, roadmap review #4 §1), used by
tests/m1pos/test_admit_promote.py (standard library only, strict types, no numpy):

  14293d2  SINTGRL EMAX rescale MAX(0., fac*AC2) (swancom1.ftn:5819): IEEE -0.0f -> +0.0f is exact Fortran and is
           device-counted in kM1CntEmaxNegZero (strict and prod); every true x < 0 and NaN stays fail-closed in
           kM1CntEmaxClamp.  Witnesses: m1pos_unit / m1pos_unit_prod 10e (rc 0, final failures == 0, the 10e check
           strings compiled into the binary) and, per hosted deck, the dispatch counters of the release run
           (emax_negzero / emax_clamp / emax_rescale are reported for every M1-POS deck; emax_clamp must be 0).
  ec73f8b  KSCIP1 (swanser.ftn:694-725) SND == 2.5 / SND == 1e-6 ties and SND < 1e-6 admitted by build_tables
           (tcase.cpp:1243); SWPSEL projection exactly 0 and single-direction sectors stay refused.  Witnesses:
           m1pos_unit 10f strings, m1a_admit on a real release dispatch capsule (tables.KSCIP1_shallow_arm,
           tables.KSCIP1_exact_threshold built; tables.SWPSEL_projection_exactly_zero, tables.single_direction_sector
           refused), and hosted tie decks: a real deck whose bottom carries a float32 depth D with
           SPCSIG(IS) * SQRT(D/GRAV) == 2.5 exactly at a wet point, admitted by the strict RELEASE host on cuda and
           byte-identical to pinned serial SWAN 41.51; the tie is re-derived independently here from the dispatch
           capsule (SPCSIG, GRAV, DEPMIN, COMPDA(:,JDP2)) with an exact float32 emulation of KSCIP1's SND.

Float32 emulation: every operation of SND = SIG * SQRT(D / GRAV) is one IEEE binary32 operation rounded to nearest.
A binary64 division / square root of binary32 operands rounded once more to binary32 equals the binary32 result
(53 >= 2*24 + 2, no double-rounding error for +, -, *, /, sqrt), and the product of two binary32 values is exact in
binary64; so f32(f32(math.sqrt(f32(d / g))) * s) is the binary32 SND bit for bit.
"""
import json
import math
import os
import re
import struct
import zlib

# ------------------------------------------------------------------------------------------------ float32 helpers


def f32(x):
    """round a Python float to the nearest binary32 value (overflow -> error, never inf)"""
    return struct.unpack("<f", struct.pack("<f", x))[0]


def f32_bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def f32_next(x, up):
    """next binary32 value towards +inf (up) or -inf, for finite positive x"""
    b = f32_bits(x)
    return struct.unpack("<f", struct.pack("<I", b + 1 if up else b - 1))[0]


def snd_f32(sig, d, grav):
    """SWAN 41.51 swanser.ftn:694-698: ROOTDG = SQRT(D/GRAV); SND = SIG(IS) * ROOTDG (binary32, round to nearest)"""
    rootdg = f32(math.sqrt(f32(d / grav)))
    return f32(sig * rootdg)


def kscip_arms(spcsig, dep, grav):
    """per depth: the KSCIP1 arm census of tcase.cpp kscip1 (deep, intermediate, shallow, exact tie)"""
    arms = [0, 0, 0, 0]
    for s in spcsig:
        snd = snd_f32(s, dep, grav)
        arms[0 if snd >= 2.5 else (2 if snd < f32(1.e-6) else 1)] += 1
        if snd == 2.5 or snd == f32(1.e-6):
            arms[3] += 1
    return arms


def tie_depth(spcsig, grav, d_target, d_min, d_max, span=4000):
    """a binary32 depth D in [d_min, d_max] with SND == 2.5 exactly for some IS, closest to d_target, whose '%.9g'
    decimal text reads back to the same binary32 value (Fortran list-directed READ of a REAL is correctly rounded).
    Returns (D, IS 1-based, decimal text) or None."""
    best = None
    for i, s in enumerate(spcsig):
        d0 = f32(grav * f32(2.5 / s) * f32(2.5 / s))
        if not (d_min <= d0 <= d_max):
            continue
        cand = d0
        for _ in range(span // 2):
            cand = f32_next(cand, False)
        for _ in range(span):
            if snd_f32(s, cand, grav) == 2.5:
                txt = "%.9g" % cand
                if f32(float(txt)) == cand and d_min <= cand <= d_max:
                    if best is None or abs(cand - d_target) < abs(best[0] - d_target):
                        best = (cand, i + 1, txt)
                    break
            cand = f32_next(cand, True)
    return best


# ------------------------------------------------------------------------------------------------ capsule reader
DTYPES = {1: ("i32", 4, "<i"), 2: ("f32", 4, "<f"), 3: ("f64", 8, "<d"), 4: ("logical", 4, "<i"), 5: ("char", 1, None),
          6: ("i64", 8, "<q")}


class CapsuleError(ValueError):
    pass


def _pad8(n):
    return (8 - n % 8) % 8


def read_capsule(path):
    """strict reader of capsule format v1 (src/capsule/capsule.h): magic, version, byte-order tag, every record's
    magic / flags / reserved / padding / extent / crc32, unique names, trailer count and crc, no trailing bytes.
    Returns {name: (dtype_name, shape tuple of rank, payload bytes)}; any violation -> CapsuleError."""
    with open(path, "rb") as f:
        b = f.read()
    if len(b) < 16 or b[:8] != b"SWGCAPS1":
        raise CapsuleError("not a capsule (magic)")
    ver, tag = struct.unpack_from("<II", b, 8)
    if ver != 1 or tag != 0x01020304:
        raise CapsuleError("version / byte order tag")
    off, out, crcs = 16, {}, b""
    while True:
        if len(b) - off >= 16 and b[off:off + 8] == b"SWGCEND1":
            break
        if len(b) - off < 120:
            raise CapsuleError("truncated before the trailer")
        rec0 = off
        magic, klass, dtype, rank = struct.unpack_from("<IIII", b, off)
        shape = struct.unpack_from("<4q", b, off + 16)
        lbound = struct.unpack_from("<4q", b, off + 48)
        count, nbytes = struct.unpack_from("<QQ", b, off + 80)
        flags, name_len, unit_len, reserved = struct.unpack_from("<IIII", b, off + 96)
        if magic != 0x43455253 or flags > 1 or reserved != 0 or dtype not in DTYPES or not (0 <= rank <= 4):
            raise CapsuleError(f"record header at byte {off}")
        if klass not in (1, 2, 3, 4) or name_len == 0 or name_len > 64 or unit_len > 64:
            raise CapsuleError(f"record class / name at byte {off}")
        if any(shape[i] != 1 for i in range(rank, 4)) or any(lbound[i] != 1 for i in range(rank, 4)):
            raise CapsuleError(f"non-canonical unused extents at byte {off}")
        if any(shape[i] < 0 for i in range(rank)):
            raise CapsuleError(f"negative extent at byte {off}")
        if dtype == 5 and rank != 1:
            raise CapsuleError(f"char entry of rank {rank} at byte {off}")
        sentinel = struct.unpack_from("<q", b, off + 112)[0]
        if (flags == 1 and dtype not in (1, 6)) or (flags == 0 and sentinel != 0):
            raise CapsuleError(f"sentinel at byte {off}")
        off += 120
        names = name_len + unit_len
        if len(b) - off < names + _pad8(names):
            raise CapsuleError("truncated record header")
        name = b[off:off + name_len].decode("ascii")
        if any(x != 0 for x in b[off + names:off + names + _pad8(names)]):
            raise CapsuleError(f"non-zero padding in {name}")
        off += names + _pad8(names)
        n = 1
        for i in range(rank):
            n *= shape[i]
        w = DTYPES[dtype][1]
        if count != n or nbytes != n * w:
            raise CapsuleError(f"{name}: count/bytes disagree with shape")
        if len(b) - off < nbytes + _pad8(nbytes) + 8:
            raise CapsuleError(f"truncated payload of {name}")
        payload = b[off:off + nbytes]
        off += nbytes
        if any(x != 0 for x in b[off:off + _pad8(nbytes)]):
            raise CapsuleError(f"non-zero payload padding in {name}")
        off += _pad8(nbytes)
        crc, z = struct.unpack_from("<II", b, off)
        if z != 0 or zlib.crc32(b[rec0:off]) != crc:
            raise CapsuleError(f"CHECKSUM mismatch in {name}")
        off += 8
        if name in out:
            raise CapsuleError(f"duplicate entry {name}")
        out[name] = (DTYPES[dtype][0], tuple(shape[:rank]), payload)
        crcs += struct.pack("<I", crc)
    nrec, tcrc = struct.unpack_from("<II", b, off + 8)
    if nrec != len(out) or tcrc != zlib.crc32(crcs) or off + 16 != len(b):
        raise CapsuleError("trailer count / checksum / trailing bytes")
    return out


def cap_values(cap, name, dtype=None):
    if name not in cap:
        raise CapsuleError(f"capsule has no {name}")
    dt, shape, payload = cap[name]
    if dtype is not None and dt != dtype:
        raise CapsuleError(f"{name} is {dt}, expected {dtype}")
    fmt = DTYPES[[k for k, v in DTYPES.items() if v[0] == dt][0]][2]
    if fmt is None:
        return payload
    n = len(payload) // struct.calcsize(fmt)
    return list(struct.unpack("<%d%s" % (n, fmt[1]), payload)), shape


def cap_scalar(cap, name, dtype):
    v, shape = cap_values(cap, name, dtype)
    if len(v) != 1:
        raise CapsuleError(f"{name} is not a scalar")
    return v[0]


def kscip_witness(capsule_path):
    """independent re-derivation of KSCIP1's arms over every wet point (DEP2 > DEPMIN, points 2..MCGRD; slot 1 is the
    permanent-dry point) of a dispatch capsule: SPCSIG (f32, MSC), GRAV, DEPMIN, COMPDA (f32, MCGRD x MCMVAR), JDP2."""
    cap = read_capsule(capsule_path)
    sig, (msc,) = cap_values(cap, "SPCSIG", "f32")
    grav = cap_scalar(cap, "GRAV", "f32")
    depmin = cap_scalar(cap, "DEPMIN", "f32")
    compda, cshape = cap_values(cap, "COMPDA", "f32")
    jdp2 = cap_scalar(cap, "JDP2", "i32")
    if len(cshape) != 2 or not (1 <= jdp2 <= cshape[1]):
        raise CapsuleError(f"COMPDA shape {cshape} / JDP2 {jdp2}")
    mcgrd = cshape[0]
    col = compda[(jdp2 - 1) * mcgrd:jdp2 * mcgrd]
    wet = ties = tie_points = shallow = 0
    tie_ks = []
    for k in range(1, mcgrd):
        d = col[k]
        if not (d > depmin):
            continue
        wet += 1
        a = kscip_arms(sig, d, grav)
        shallow += a[2]
        if a[3]:
            ties += a[3]
            tie_points += 1
            if len(tie_ks) < 8:
                tie_ks.append({"k": k + 1, "dep2_bits": "0x%08x" % f32_bits(d), "ties": a[3]})
    return {"msc": msc, "mcgrd": mcgrd, "wet_points": wet, "tie_bins": ties, "tie_points": tie_points,
            "shallow_bins": shallow, "first_ties": tie_ks, "grav_bits": "0x%08x" % f32_bits(grav)}


def plan_from_capsule(capsule_path, d_target, d_min, d_max):
    """the tie depth for a deck whose spectral grid is the probe capsule's (SPCSIG, GRAV)"""
    cap = read_capsule(capsule_path)
    sig, _ = cap_values(cap, "SPCSIG", "f32")
    grav = cap_scalar(cap, "GRAV", "f32")
    r = tie_depth(sig, grav, d_target, d_min, d_max)
    if r is None:
        return None
    d, is_, txt = r
    return {"depth": d, "depth_text": txt, "depth_bits": "0x%08x" % f32_bits(d), "is": is_,
            "sig_bits": "0x%08x" % f32_bits(sig[is_ - 1]), "grav_bits": "0x%08x" % f32_bits(grav)}


# ------------------------------------------------------------------------------------------------ bottom file edit
NUM = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eEdD][-+]?\d+)?")


def set_bottom_values(path, indices, text):
    """replace the numbers at 0-based positions `indices` (file order of a FREE-format READINP file) by `text`;
    the file must hold only numbers and whitespace"""
    raw = open(path, encoding="latin-1").read()
    toks = list(NUM.finditer(raw))
    if NUM.sub("", raw).strip():
        raise ValueError(f"{path}: not a plain FREE-format number file")
    if any(not (0 <= i < len(toks)) for i in indices):
        raise ValueError(f"{path}: index outside 0..{len(toks) - 1}")
    want = set(indices)
    out, pos = [], 0
    for i, m in enumerate(toks):
        out.append(raw[pos:m.start()])
        out.append(text if i in want else m.group(0))
        pos = m.end()
    out.append(raw[pos:])
    with open(path, "w", encoding="latin-1") as f:
        f.write("".join(out))
    return len(toks)


def bottom_value(path, index):
    toks = NUM.findall(open(path, encoding="latin-1").read())
    return float(toks[index].replace("d", "e").replace("D", "e"))


# ------------------------------------------------------------------------------------------------ judges
M1POS_UNIT_STRINGS = (b"10e EMAX -0.0f counted in emax_negzero with emax_clamp==0",
                      b"10e EMAX true negative -1e-10f stays fail-closed in emax_clamp",
                      b"10e m1_max0 -0.0 -> +0.0 allowed", b"10e m1f_max0 NaN stays uncovered",
                      b"10f KSCIP1 arm census (2 deep, 3 mid, 2 shallow, 2 tie)", b"10f KSCIP1 bit-exact vs verbatim swanser.o idx=",
                      b"10f build_m1pos_tables admits SND==2.5f tie cleanly: ")


def judge_m1pos_unit(rc, out, profile, binary_bytes):
    """m1pos_unit[_prod] (stdout+stderr): rc 0, no "FAIL: " line, exactly one JSON object with "failures" and it is
    the last JSON line (strict parse), ok true, failures int 0, fp_profile, and the
    10e/10f check strings compiled into the binary (deletion-sensitive: removing the hotfix checks fails here)"""
    from tests.lib import swg_evidence as E
    why, fin = [], []
    for ln in out.splitlines():
        if ln.startswith("{"):
            try:
                fin.append(E.loads_strict(ln))
            except ValueError as ex:
                why.append(f"parse {ex}")
    if rc != 0:
        why.append(f"rc {rc}")
    finals = [x for x in fin if isinstance(x, dict) and "failures" in x]
    f = finals[0] if len(finals) == 1 and fin and fin[-1] is finals[0] else None
    if not (f and f.get("ok") is True and f.get("fp_profile") == profile and E.is_exact_int(f.get("failures"))
            and f["failures"] == 0):
        why.append(f"final {finals!r}"[:300])
    if re.search(r"(?m)^FAIL: ", out):
        why.append("FAIL: line in the output")
    missing = [s.decode() for s in M1POS_UNIT_STRINGS if s not in binary_bytes]
    if missing:
        why.append(f"10e/10f checks not in the binary: {missing}")
    return not why, why


M1A_ADMIT_REQUIRED = ("tables.KSCIP1_shallow_arm", "tables.KSCIP1_exact_threshold", "tables.SWPSEL_projection_exactly_zero",
                      "tables.single_direction_sector")


def judge_m1a_admit(rc, doc, backend):
    """m1a_admit --json on a real capsule: rc 0, ok true, backend, the four KSCIP1 / SWPSEL / sector checks present and
    passing (KSCIP1 arms built with kscip_shallow / kscip_tie > 0; SWPSEL zero and single sector refused), every
    check passing"""
    why = []
    if rc != 0:
        why.append(f"rc {rc}")
    if not isinstance(doc, dict) or doc.get("ok") is not True or doc.get("backend") != backend:
        return False, why + [f"doc ok/backend {doc.get('ok') if isinstance(doc, dict) else doc!r}"]
    cs = doc.get("checks")
    if not isinstance(cs, dict) or not cs:
        return False, why + ["no checks"]
    for n in M1A_ADMIT_REQUIRED:
        c = cs.get(n)
        if not (isinstance(c, dict) and c.get("pass") is True):
            why.append(f"{n} {c!r}")
    sh = str((cs.get("tables.KSCIP1_shallow_arm") or {}).get("why"))
    th = str((cs.get("tables.KSCIP1_exact_threshold") or {}).get("why"))
    m1, m2 = re.fullmatch(r"kscip_shallow=([1-9][0-9]*)", sh), re.fullmatch(r"kscip_tie=([1-9][0-9]*)", th)
    if not (m1 and m2):
        why.append(f"arm counts {sh!r} {th!r}")
    for n in ("tables.SWPSEL_projection_exactly_zero", "tables.single_direction_sector"):
        w = str((cs.get(n) or {}).get("why"))
        if "TABLES BUILT" in w or "an arm without a fixture is reached" not in w:
            why.append(f"{n} not refused by build_tables: {w[:120]!r}")
    bad = [n for n, c in cs.items() if not (isinstance(c, dict) and c.get("pass") is True)]
    if bad:
        why.append(f"failing checks {bad}")
    return not why, why


def judge_counters(recs, want_negzero_min=None):
    """EMAX counters of every dispatch of a hosted run.  slice "m1pos": solve.counters object with integer emax_clamp,
    emax_negzero, emax_rescale (14293d2 counts -0.0f in emax_negzero); slice "coastal": solve.coastal.counters object
    with integer emax_clamp, emax_rescale (the coastal slice has no emax_negzero counter, it contributes 0).  Any other
    slice or a missing object is a failure.  The summed emax_clamp must be 0; with want_negzero_min the summed
    emax_negzero must reach it"""
    from tests.lib import swg_evidence as E
    ds = [r for r in recs if isinstance(r, dict) and r.get("type") == "dispatch"]
    why, tot = ([] if ds else ["no dispatch"]), {"emax_negzero": 0, "emax_clamp": 0, "emax_rescale": 0}
    slices = []
    for r in ds:
        sv = r.get("solve") if isinstance(r.get("solve"), dict) else {}
        sl = sv.get("slice")
        slices.append(sl)
        if sl == "m1pos":
            c, keys = sv.get("counters"), ("emax_negzero", "emax_clamp", "emax_rescale")
        elif sl == "coastal":
            co = sv.get("coastal") if isinstance(sv.get("coastal"), dict) else {}
            c, keys = co.get("counters"), ("emax_clamp", "emax_rescale")
        else:
            why.append(f"slice {sl!r} has no EMAX counters")
            continue
        if not isinstance(c, dict):
            why.append(f"{sl}: no counters object")
            continue
        for k in keys:
            if not E.is_exact_int(c.get(k)) or c[k] < 0:
                why.append(f"{sl}: {k} {c.get(k)!r}")
            else:
                tot[k] += c[k]
    if tot["emax_clamp"] != 0:
        why.append(f"emax_clamp {tot['emax_clamp']}")
    if want_negzero_min is not None and tot["emax_negzero"] < want_negzero_min:
        why.append(f"emax_negzero {tot['emax_negzero']} < {want_negzero_min}")
    tot["slices"] = sorted(set(str(x) for x in slices))
    return not why, sorted(set(why)), tot



# ------------------------------------------------------------------------------------------------ selftest support
_REV = {v[0]: (k, v[1], v[2]) for k, v in DTYPES.items()}


def write_capsule(path, entries):
    """capsule format v1 writer for the selftest: entries = [(name, dtype_name, shape tuple, values)]"""
    body, crcs = [b"SWGCAPS1" + struct.pack("<II", 1, 0x01020304)], b""
    for name, dt, shape, vals in entries:
        code, w, fmt = _REV[dt]
        n = 1
        for e in shape:
            n *= e
        payload = struct.pack("<%d%s" % (n, fmt[1]), *vals)
        nb = name.encode("ascii")
        rank = len(shape)
        hdr = (struct.pack("<IIII", 0x43455253, 1, code, rank) + struct.pack("<4q", *(list(shape) + [1] * (4 - rank)))
               + struct.pack("<4q", 1, 1, 1, 1) + struct.pack("<QQ", n, n * w) + struct.pack("<IIII", 0, len(nb), 0, 0)
               + struct.pack("<q", 0))
        rec = hdr + nb + b"\0" * _pad8(len(nb)) + payload + b"\0" * _pad8(len(payload))
        crc = zlib.crc32(rec)
        body.append(rec + struct.pack("<II", crc, 0))
        crcs += struct.pack("<I", crc)
    body.append(b"SWGCEND1" + struct.pack("<II", len(entries), zlib.crc32(crcs)))
    with open(path, "wb") as f:
        f.write(b"".join(body))


def _selftest_entries():
    grav = f32(9.81)
    sig = [f32(2 * math.pi * f) for f in (0.1, 0.2, 0.3)]
    d, _, _ = tie_depth(sig, grav, 38.8, 1.0, 1000.0)
    dep2 = [0.0, d, 5.0, 0.0]          # slot 1 (permanent dry), one tie point, one ordinary wet point, one dry point
    compda = [0.0] * 4 + dep2          # COMPDA(MCGRD=4, MCMVAR=2), column-major, JDP2 = 2
    return [("SPCSIG", "f32", (3,), sig), ("GRAV", "f32", (), [grav]), ("DEPMIN", "f32", (), [f32(0.05)]),
            ("COMPDA", "f32", (4, 2), compda), ("JDP2", "i32", (), [2])]


def write_capsule_selftest(path):
    write_capsule(path, _selftest_entries())


def capsule_tamper_selftest(good, bad):
    """every tampered copy of the selftest capsule must be refused by read_capsule; returns the accepted tamper names"""
    raw = open(good, "rb").read()
    ent = _selftest_entries()
    t = {"payload_bit": raw[:200] + bytes([raw[200] ^ 1]) + raw[201:], "truncated": raw[:-9], "trailing_byte": raw + b"\0",
         "magic": b"SWGCAPS2" + raw[8:], "version": raw[:8] + struct.pack("<I", 2) + raw[12:],
         "trailer_count": raw[:-8] + struct.pack("<I", len(ent) + 1) + raw[-4:]}
    acc = []
    for k, b in t.items():
        with open(bad, "wb") as f:
            f.write(b)
        try:
            read_capsule(bad)
            acc.append(k)
        except (CapsuleError, struct.error, UnicodeDecodeError):
            pass
    for k, e in {"duplicate_entry": ent + [ent[1]], "compda_rank1": ent[:3] + [("COMPDA", "f32", (8,), ent[3][3])] + ent[4:]}.items():
        write_capsule(bad, e)
        try:
            if k == "duplicate_entry":
                read_capsule(bad)
            else:
                kscip_witness(bad)
            acc.append(k)
        except CapsuleError:
            pass
    return acc


def kscip_arms_selftest():
    """float32 KSCIP1 arms: the tie depth gives SND == 2.5 exactly (counted deep and tie), its binary32 neighbour below
    does not, a near-zero depth is shallow"""
    ent = _selftest_entries()
    sig, grav = ent[0][3], ent[1][3][0]
    d, is_, txt = tie_depth(sig, grav, 38.8, 1.0, 1000.0)
    below = f32_next(d, False)
    return (snd_f32(sig[is_ - 1], d, grav) == 2.5 and f32(float(txt)) == d and snd_f32(sig[is_ - 1], below, grav) < 2.5
            and kscip_arms(sig, d, grav)[3] == 1 and kscip_arms(sig, d, grav)[0] >= 1
            and kscip_arms(sig, below, grav)[3] == 0 and kscip_arms(sig, 1e-14, grav)[2] == 3)


if __name__ == "__main__":
    import sys
    if len(sys.argv) == 3 and sys.argv[1] == "--witness":
        print(json.dumps(kscip_witness(sys.argv[2])))
    elif len(sys.argv) == 3 and sys.argv[1] == "--names":
        print(json.dumps({k: [v[0], list(v[1])] for k, v in read_capsule(sys.argv[2]).items()}))
    else:
        print("usage: test_admit_promote_hotfix.py --witness|--names <capsule>", file=sys.stderr)
        sys.exit(2)
